#!/usr/bin/env bash
# Build the exact previously verified original-engine arm64 JNI modules.
# No network media protocol is enabled. Binaries are kept only in CI scratch.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
W="${1:?private build work directory required}"
NDK="${ANDROID_NDK_HOME:?exact Android NDK r28c required}"
grep -q '28.2.13676358' "$NDK/source.properties"
T="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
SRC="$ROOT/android/app/src/originalAutoMixPrivate/cpp"
mkdir -p "$W/deps" "$W/native/arm64-v8a"
W="$(cd "$W" && pwd)"
cd "$W/deps"
# Exact original Rubber Band R3 source, no demo music. Use full pinned commit.
if [ ! -d rubberband/.git ]; then
  git init -q rubberband
  git -C rubberband remote add origin https://github.com/breakfastquay/rubberband.git
  git -C rubberband fetch --depth 1 origin 1d95888bec3ae0a17c0c4af791810d5a63f6bc35
  git -C rubberband checkout --detach FETCH_HEAD
fi
test "$(git -C rubberband rev-parse HEAD)" = 1d95888bec3ae0a17c0c4af791810d5a63f6bc35
cat > android-arm64.cross <<EOF
[binaries]
c = '$T/aarch64-linux-android23-clang'
cpp = '$T/aarch64-linux-android23-clang++'
ar = '$T/llvm-ar'
strip = '$T/llvm-strip'
[host_machine]
system = 'android'
cpu_family = 'aarch64'
cpu = 'aarch64'
endian = 'little'
[properties]
needs_exe_wrapper = true
[built-in options]
c_args = ['-fPIC']
cpp_args = ['-fPIC']
EOF
meson setup rubberband-arm64 rubberband --cross-file android-arm64.cross \
  -Ddefault_library=static -Dbuildtype=release -Dfft=builtin -Dresampler=builtin \
  -Djni=disabled -Dladspa=disabled -Dlv2=disabled -Dvamp=disabled -Dcmdline=disabled -Dtests=disabled
meson compile -C rubberband-arm64 -j 3
test -s rubberband-arm64/librubberband.a

# Exact original FFmpeg/soxr source archives; local decode only.
curl -fL --retry 3 https://ffmpeg.org/releases/ffmpeg-7.1.6.tar.xz -o ffmpeg-7.1.6.tar.xz
echo 'd1406dea139dba8b99409d78222272fe25fe30cc5dad7e11c70874f45e4ed17f  ffmpeg-7.1.6.tar.xz' | sha256sum -c
tar -xJf ffmpeg-7.1.6.tar.xz
mkdir -p ffmpeg-arm64
cd ffmpeg-arm64
../ffmpeg-7.1.6/configure --target-os=android --arch=aarch64 --enable-cross-compile \
  --cc="$T/aarch64-linux-android23-clang" --cxx="$T/aarch64-linux-android23-clang++" \
  --ar="$T/llvm-ar" --ranlib="$T/llvm-ranlib" --nm="$T/llvm-nm" --strip="$T/llvm-strip" \
  --disable-everything --disable-autodetect --disable-programs --disable-doc \
  --disable-network --disable-avdevice --disable-avfilter --disable-swscale --disable-postproc \
  --enable-static --disable-shared --enable-pic --enable-avformat --enable-avcodec \
  --enable-avutil --enable-swresample --enable-protocol=file \
  --enable-demuxer=mp3,mov,flac,ogg,wav,matroska,aac \
  --enable-parser=mpegaudio,aac,flac,opus,vorbis \
  --enable-decoder=mp3,mp3float,aac,flac,alac,opus,vorbis,pcm_s16le,pcm_s24le,pcm_s32le,pcm_f32le,pcm_f64le \
  --extra-cflags=-fPIC > "$W/ffmpeg-config.log" 2>&1
make -j 3 > "$W/ffmpeg-build.log" 2>&1
cd ..
python3 - <<'PY'
import hashlib,json,urllib.request
j=json.load(urllib.request.urlopen("https://pypi.org/pypi/soxr/1.2.0/json",timeout=30))
a=next(x for x in j["urls"] if x["packagetype"]=="sdist")
raw=urllib.request.urlopen(a["url"],timeout=120).read()
assert hashlib.sha256(raw).hexdigest()=="e48aa895fe907029c83b0c3b3e711514d99fc70caf5cb30e85f932b797fefeef"
open("soxr-1.2.0.tar.gz","wb").write(raw)
PY
tar -xf soxr-1.2.0.tar.gz
cmake -S soxr-1.2.0/libsoxr -B soxr-arm64 \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-23 -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF -DWITH_OPENMP=OFF -DWITH_LSR_BINDINGS=OFF \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build soxr-arm64 -j 3
CC="$T/aarch64-linux-android23-clang++"
OUT="$W/native/arm64-v8a"
"$CC" -std=c++17 -O2 -fPIC -shared -static-libstdc++ -Wl,-z,max-page-size=16384 \
  -Irubberband/rubberband \
  "$SRC/jni.cpp" "$SRC/cue_detr.cpp" "$SRC/demucs_stft.cpp" "$SRC/rhythm_analysis.cpp" \
  "$SRC/transition_timing.cpp" "$SRC/transition_prepare.cpp" "$SRC/transition_mix.cpp" \
  "$SRC/rubberband_r3.cpp" rubberband-arm64/librubberband.a \
  -o "$OUT/libautomix_native.so"
"$CC" -std=c++17 -O2 -fPIC -shared -static-libstdc++ -Wl,-z,max-page-size=16384 \
  -Wl,--exclude-libs,ALL -Wl,-Bsymbolic -Iffmpeg-7.1.6 -Iffmpeg-arm64 \
  -Isoxr-1.2.0/libsoxr/src "$SRC/media_decode.cpp" "$SRC/media_decode_jni.cpp" \
  -Wl,--start-group ffmpeg-arm64/libavformat/libavformat.a ffmpeg-arm64/libavcodec/libavcodec.a \
  ffmpeg-arm64/libswresample/libswresample.a ffmpeg-arm64/libavutil/libavutil.a \
  soxr-arm64/src/libsoxr.a -Wl,--end-group -lm -ldl -o "$OUT/libautomix_decode.so"
# Verify ABI, required JNI exports and Android 16KiB LOAD segment alignment.
for library in "$OUT"/*.so; do
  # Capture complete readelf output: grep -q on a pipe can close early,
  # making llvm-readelf fail with a broken pipe under pipefail.
  "$T/llvm-readelf" -h "$library" > "$W/elf-header.txt"
  "$T/llvm-readelf" -l "$library" > "$W/elf-segments.txt"
  "$T/llvm-readelf" --dyn-syms --wide "$library" > "$W/elf-symbols.txt"
  grep -q 'AArch64' "$W/elf-header.txt"
  awk '/ LOAD / {if ($NF != "0x4000") bad=1; n++} END {if(n<1 || bad) exit 1}' "$W/elf-segments.txt"
  grep -q Java_com_soulstream_app_automix_ "$W/elf-symbols.txt"
  sha256sum "$library"
done
echo 'Original Android JNI modules verified ARM64 API23 / 16KiB ELF alignment'
