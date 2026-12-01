{ pkgs, ... }:

{
  packages = with pkgs; [
    gcc
    llvmPackages.clang
    llvmPackages.clang-tools
    openmpi
    cmake
    ninja
    just
    python3
  ];
}
