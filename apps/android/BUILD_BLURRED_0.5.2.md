# Rebuild app 0.5.2 with the blurred demo clips — prompt for Claude Code on the build machine

Paste everything below the line into Claude Code, opened in a clone of this repository on a machine with JDK 17 and the
Android SDK. Goal: an APK equal to release `adas-thesis-v0.5.2-20261207` except for the 10 demo clips, which are now
blurred (faces and plates, Meta EgoBlur Gen2, plus hand-placed boxes for painted registration numbers; checked by eye).
The blurred clips are in git (commit 35d1143d); blur logs are in `scripts/demo/blur/`.

---

Build the `adastest` debug APK of this repository with the blurred demo clips. Do not change code, models, versions or
gradle settings. Stop and tell me if any step fails; do not install system software without asking me.

1. **Code.** `git fetch origin && git checkout 7286311a` (main, with the blurred clips). `git status` must be clean.
2. **Clips.** Check the 10 clips against the list below with `sha256sum apps/android/app/src/proto/assets/scenarios/scenario_*.mp4`
   (PowerShell: `Get-FileHash -Algorithm SHA256`). All 10 must match; if one does not, stop (wrong commit, or Git LFS/autocrlf changed the file).

   ```
   ffede055d02d5370a21de4a543ae25708f409fe2f4b543cdfeb0d7a1593a8155  scenario_01.mp4
   1116a2f252a41045d4ed7ae271fd538ac0918534b793aab80684d088802c5fa2  scenario_02.mp4
   d8fccd2315b9ba6d8869c8218c2da0312426b7650293da775f01438a23cde2f9  scenario_03.mp4
   58825223ed7d9e38d8b8c3b2a5e2120d26b2af6ef52a78a7553e48225709fca1  scenario_04.mp4
   c26e7c2815b33b27df470e8f3ed43f5b6fea47eb5367da2091a5b9d53d5f71d9  scenario_05.mp4
   5cd7128f33dca267db2925e08020d9a58c402b77737f880e021d60369d50fec3  scenario_06.mp4
   d729034d8fd6cb7d15997e944c93fdb13501201dfb79629dc0515faa4af6586f  scenario_07.mp4
   cbe5151d4f559dd95cca5856440f6c16a7e5c941dd6df1a13b66a5dbd406a1b5  scenario_08.mp4
   2992382a1332319666a44acd482c414c7cb90b7625895c8114e052854b64026b  scenario_09.mp4
   aafeb275052edca525dfdb46967eb436439d5f5139dd4b10ca0623561eb3c8e3  scenario_10.mp4
   ```
3. **Models from the 0.5.2 APK.** The phone models are not in git (`*.onnx`, `*.tflite` are ignored). Take them from the
   released APK, so they are byte for byte the ones 0.5.2 shipped:
   - Download `ADAS-Thesis-0.5.2-adastest-20261207.apk` (889 MB) and its `.sha256` from the GitHub release
     `adas-thesis-v0.5.2-20261207`, into a folder outside the repo. Check the sha256.
   - With Python `zipfile`, copy every entry `assets/**/*.onnx` and `assets/**/*.tflite` to
     `apps/android/app/src/proto/assets/<same path after assets/>`, except `assets/models/clrnet-r18.onnx`, which goes to
     `apps/android/app/src/marking2/assets/models/clrnet-r18.onnx` (see `build.gradle.kts` sourceSets).
   - Then every `assets/**` entry of the APK must exist under `src/proto/assets`, `src/marking2/assets` or
     `src/main/assets`. List any that do not and stop.
4. **Toolchain.** JDK 17 (`java -version`), `apps/android/local.properties` with `sdk.dir=<Android SDK>`. Gradle downloads
   the AARs (onnxruntime-android-qnn 1.29.0, litert 1.4.2) itself.
5. **Signing key.** 0.5.2 was signed with the debug key of the team leader's PC. To install over the old app, copy that
   `debug.keystore` into `%USERPROFILE%\.android\debug.keystore` on this machine (the team leader gives it to you by hand;
   never commit it or upload it). Without it the APK still builds, but phones must uninstall 0.5.2 first.
6. **Build and test.** From `apps/android`:
   `gradlew.bat :app:testAdastestDebugUnitTest :app:assembleAdastestDebug` → `BUILD SUCCESSFUL`, 0 test failures.
   Output: `apps/android/app/build/outputs/apk/adastest/debug/app-adastest-debug.apk`.
7. **Prove that only the clips changed.** Run this with the old and the new APK:

   ```python
   import sys, zipfile
   old, new = (zipfile.ZipFile(p) for p in sys.argv[1:3])
   o = {i.filename: i.CRC for i in old.infolist()}
   n = {i.filename: i.CRC for i in new.infolist()}
   meta = lambda f: f.startswith("META-INF/")
   diff = sorted(f for f in o.keys() | n.keys() if o.get(f) != n.get(f) and not meta(f))
   print("\n".join(diff) or "(none)")
   ```

   Allowed in the list: the 10 `assets/scenarios/scenario_NN.mp4`. Also allowed and to be reported, not fixed:
   `classes*.dex`, `resources.arsc` or `assets/dexopt/*` if the build tools differ from the 0.5.2 machine. Anything under
   `assets/models/`, `lib/` or the other assets must NOT differ; if it does, stop and report.
   Also check that the clips are stored, not deflated: `zipfile.ZipFile(new).getinfo("assets/scenarios/scenario_01.mp4").compress_type == 0`.
8. **Phone.** Install on the Galaxy A73 (`adb install -r`), open ON-DEVICE ADAS – VIDEO REPLAY, play all 10 `▶ NN` rows:
   each must open, load GPS and show blurred faces/plates. Note any frame where a plate or face is still readable.
9. **Hand back.** Rename to `ADAS-Thesis-0.5.2b-adastest-<yyyymmdd>.apk`, write its sha256, and report: the diff list of
   step 7, the test count of step 6, the phone result of step 8. The team leader replaces the asset on the GitHub release.
