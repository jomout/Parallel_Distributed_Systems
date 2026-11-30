{ pkgs, ... }:

{
  packages = with pkgs; [
    gcc
    llvmPackages.clang
    llvmPackages.clang-tools
    llvmPackages.openmp
    cmake
    ninja
    just
  ];

  profiles.opencilk.module = { pkgs, ... }: {
    packages = [ (pkgs.callPackage ./nix/opencilk.nix { }) ];
  };
}
