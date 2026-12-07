{
  description = "Template flake for uv projects.";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
  {
    self,
    nixpkgs,
    uv2nix,
    pyproject-nix,
    pyproject-build-systems,
    ...
  }:
  let
    inherit (nixpkgs) lib;

    forAllSystems = lib.genAttrs lib.systems.flakeExposed;

    projectName = "template";

    workspace = uv2nix.lib.workspace.loadWorkspace {
      workspaceRoot = ./.;
    };

    overlay = workspace.mkPyprojectOverlay {
      sourcePreference = "wheel";
    };

    pyprojectOverrides = final: prev:
      let
        buildSystemOverrides = {
          # shapely.setuptools = [];
        };
      in
      builtins.mapAttrs (
        name: spec: prev.${name}.overrideAttrs (old: {
          nativeBuildInputs = (old.nativeBuildInputs or []) ++ final.resolveBuildSystem spec;
        })
      ) buildSystemOverrides;

    pythonSets = forAllSystems (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        python = pkgs.python313;
      in
      (pkgs.callPackage pyproject-nix.build.packages {
        inherit python;
      }).overrideScope (lib.composeManyExtensions [
        pyproject-build-systems.overlays.wheel
        overlay
        pyprojectOverrides
        (final: _prev:
          let
            inherit (final) pkgs;
            hacks = pkgs.callPackage pyproject-nix.build.hacks { };
          in
          {
            # tkinter = hacks.nixpkgsPrebuilt {
            #   from = python.pkgs.tkinter;
            # };
          }
        )
      ])
    );

    deps = {
      # tkinter = [ ];
    };
  in
  {
    packages = forAllSystems (system: {
      default = pythonSets.${system}.mkVirtualEnv projectName (
        workspace.deps.default // deps
      ).overrideAttrs(old: {
        venvIgnoreCollisions = [ "*" ];
      }) // {
        meta.mainProgram = projectName;
      };
    });

    container = forAllSystems (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
      in
      pkgs.dockerTools.buildLayeredImage {
        name = projectName;
        tag = "latest";
        config.Cmd = [ lib.getExe self.packages.${system}.default ];
      }
    );

    devShells = forAllSystems (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};

        editableOverlay = workspace.mkEditablePyprojectOverlay {
          root = "$REPO_ROOT";
        };

        pythonSet = pythonSets.${system}.overrideScope editableOverlay;

        # R + LaTeX toolchain for the RMarkdown paper (paper/).
        rEnv = pkgs.rWrapper.override {
          packages = with pkgs.rPackages; [
            rmarkdown
            knitr
            bookdown
            tidyverse
            jsonlite
            kableExtra
            patchwork
          ];
        };

        tex = pkgs.texlive.combine {
          inherit (pkgs.texlive)
            scheme-medium
            collection-latexextra
            collection-fontsrecommended
            inconsolata
            ;
        };

        virtualenv = (pythonSet.mkVirtualEnv projectName (
          workspace.deps.all // deps
        )).overrideAttrs(old: {
          venvIgnoreCollisions = [ "*" ];
        });
      in
      {
        default = pkgs.mkShell {
          packages = [ virtualenv ] ++ (with pkgs; [
            basedpyright
            ruff
            uv
            pandoc
            gnumake
            zip
          ]) ++ [ rEnv tex ];

          env = {
            UV_NO_SYNC = "1";
            UV_PYTHON = pythonSet.python.interpreter;
            UV_PYTHON_DOWNLOADS = "never";
          };

          shellHook = ''
            unset PYTHONPATH
            export REPO_ROOT=$(git rev-parse --show-toplevel)
          '';
        };
      }
    );
  };
}
