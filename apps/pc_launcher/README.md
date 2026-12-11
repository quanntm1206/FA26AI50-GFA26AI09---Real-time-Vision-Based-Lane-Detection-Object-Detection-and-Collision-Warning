# ADAS PC launcher (Windows)

One-click Tk launcher for the research live app. **Not a safety system.**

## Run from source

```powershell
python apps/pc_launcher/launcher.py
```

Config: `launcher_config.json` next to the script (or next to the `.exe` when frozen).

Self-test (prints commands only, exits 0):

```powershell
python apps/pc_launcher/launcher.py --selftest
```

## Buttons

| Button | Action |
|--------|--------|
| Start | `wsl.exe -d Ubuntu-E -e bash -lc '<repo_wsl>/scripts/app/run_live_khang.sh'`, log stdout, poll `/api/health` (180 s), open Edge `--app=` dashboard |
| Stop | `pkill -INT -f adas_baselines.app.live_server` in WSL; also on window close |
| Open dashboard | Edge app mode → `http://127.0.0.1:8765/` (fallback: default browser) |
| Open recordings | Opens `recordings_dir` (default `$ADAS_DEMO_HOME/sessions`, `~/adas_demo/sessions` when unset; the bundled `launcher_config.json` keeps the team PC's `C:/adas_demo/sessions`) |
| Run demo clip | Windows `python tools/phone_sim.py` with `demo_video` / `demo_session_dir` from config |
| ADB reverse | `adb reverse tcp:5600 tcp:5600` if adb is at `E:/Android/Sdk/platform-tools/adb.exe` or on PATH |

Phone hints shown in the window: USB reverse, Wi-Fi `<PC IPv4>:5600`, and PC→phone `adb forward tcp:5601 tcp:5601`.

## Build `.exe`

```powershell
powershell -ExecutionPolicy Bypass -File apps/pc_launcher/build_exe.ps1
```

Installs PyInstaller with `pip install --user` **only if missing**, then:

`pyinstaller --onefile --windowed --name ADAS_Prototype` → `build/pc_launcher/` (`build_exe.ps1 -Dist <folder>` to change it; the team used `C:/adas_demo/app/`).

## Config keys

See `launcher_config.json`. Important: `repo_wsl` (default: this checkout, as a `/mnt/<drive>/...` path; the bundled file keeps the team PC's `/mnt/e/wt_cursor_proto`), `repo_win`, `demo_video`, `demo_session_dir`, `recordings_dir`, `wsl_distro`.
