{
  autoPatchelfHook,
  fetchurl,
  gcc14,
  lib,
  stdenvNoCC,
  wrapCCWith,
  writeShellScriptBin,
  zlib,
}:

let
  unwrapped = stdenvNoCC.mkDerivation (finalAttrs: {
    pname = "opencilk-unwrapped";
    version = "3.0.0";

    src = fetchurl {
      url = "https://github.com/OpenCilk/opencilk-project/releases/download/opencilk/v3.0/opencilk-${finalAttrs.version}-x86_64-linux-gnu-ubuntu-24.04.tar.gz";
      hash = "sha256-OOFiCKDQhvcoWMICRHSgppxRmDDT0yaKgOHvUNYRaDg=";
    };

    nativeBuildInputs = [ autoPatchelfHook ];
    buildInputs = [
      (lib.getLib gcc14.cc)
      zlib
    ];
    dontUnpack = true;
    dontStrip = true;

    installPhase = ''
      runHook preInstall
      mkdir -p "$out"
      # Keep the compiler and its resource tree, including the Cilk runtime.
      tar -xzf "$src" -C "$out" --strip-components=1 --wildcards \
        '*/bin/clang' '*/bin/clang++' '*/bin/clang-19' '*/lib/clang/*'
      runHook postInstall
    '';

    passthru = {
      isClang = true;
      langCC = true;
    };

    meta.platforms = [ "x86_64-linux" ];
  });

  compiler = wrapCCWith {
    cc = unwrapped;
    gccForLibs = gcc14.cc;
  };
in
writeShellScriptBin "opencilk-clang++" ''
  exec ${compiler}/bin/clang++ "$@"
''
