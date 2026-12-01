{ pkgs, ... }:

{
  packages = with pkgs; [
    gcc
    llvmPackages.clang
    llvmPackages.clang-tools
    cmake
    ninja
    just
  ];

  profiles.cuda.module = { pkgs, ... }:
    let
      cudaPkgs = import pkgs.path {
        inherit (pkgs.stdenv.hostPlatform) system;
        config.allowUnfree = true;
      };
      cuda = cudaPkgs.cudaPackages_12_9;
      toolkit = pkgs.symlinkJoin {
        name = "ising-cuda-toolkit-${cuda.cudaMajorMinorVersion}";
        paths = [
          cuda.cuda_nvcc
          cuda.cuda_cudart
          (pkgs.lib.getOutput "include" cuda.cccl)
          # Clang's CUDA compatibility header includes curand_mtgp32_kernel.h.
          (pkgs.lib.getOutput "include" cuda.libcurand)
        ];
      };
    in
    {
      packages = [ toolkit ];
      env.CUDAToolkit_ROOT = "${toolkit}";
    };
}
