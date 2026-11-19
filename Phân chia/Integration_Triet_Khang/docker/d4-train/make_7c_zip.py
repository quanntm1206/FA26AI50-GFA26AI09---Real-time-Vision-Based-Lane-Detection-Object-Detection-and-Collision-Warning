"""Build the self-contained D4-7c package for one remote machine (pre-registered in docs/reports/review2/d4_7c_preregistration.md).
  python make_7c_zip.py --machine m2_friend|m3_laptop --out <dir> --pack-v1-id <drive id> --pack-v1-side-id <drive id>
Zip layout (root folder d4_7c_<machine>/):
  README_AGENT.md      what the remote agent must do, step by step
  fetch_inputs.ps1     use local files when name + size + sha256 match, else gdown by Drive id, else print browser links
  in_seed/             small sidecars copied into <Work>\\in\\ (pack + BDD .sha256.json)
  code/                git archive of HEAD (src/, Phan chia/Integration_Triet_Khang/, .dockerignore) + GIT_COMMIT.txt,
                       THIS_D4_MACHINE.json set to this machine
Writes <out>/d4_7c_<machine>.zip and <out>/d4_7c_<machine>.zip.sha256.json."""
import argparse, hashlib, io, json, subprocess, tarfile, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
D4_REL = "Phân chia/Integration_Triet_Khang/docker/d4-train"
JOBS = json.loads((HERE / "jobs_7c.json").read_text(encoding="utf-8"))
DRIVE_JOB = "https://drive.google.com/drive/folders/{}"
# Drive ids (ADAS/jobs/d4_20261020 and ADAS/data/packages, link-shared since D4)
FILES = {
    "d1_rfs_best.pt": {"sha256": "f5d7772fcc0bdfa5478bab06559321322dd8b6ed3ffb192b44b8586499178f89", "bytes": 22535722,
                       "id": "12HQvVkupIDyV9m-RRpqGeWjCf1tlUIgf"},
    "bdd100k_det_yolo_v2.zip": {"sha256": "ac06bdd9e770b915cb40feac2af6885b522c97c0ec3d462761f239d2f2843055",
                                "bytes": 4716392505, "id": "1U3WJSOrhJLPsZ-sDFHTqbA5DRW-0kJtU",
                                "skip_if": r"data\bdd100k_det_yolo\data_container.yaml"},
    "d4_pack_foldB.zip": {"sha256": "5e6a8a63a8c311834a0a6bc4978a8fd6c5c9221227ab10848ea34e327307dbf6",
                          "bytes": 2068492355, "id": "1VxV72HCd6WpdzxbW7Qd6dIRmkVhecFv6"},
    "d4_pack_v1.zip": {"sha256": "25006888e8982d159c492c743650a7399fc7055b3b614581b9bbddc544ba183b",
                       "bytes": 2862383570, "id": None},
}
SIDECARS = {"bdd100k_det_yolo_v2.zip.sha256.json": Path(r"G:\My Drive\ADAS\data\packages\bdd100k_det_yolo_v2.zip.sha256.json"),
            "d4_pack_foldB.zip.sha256.json": Path(r"F:\d4\d4_pack_foldB.zip.sha256.json"),
            "d4_pack_v1.zip.sha256.json": Path(r"F:\d4\d4_pack_v1.zip.sha256.json")}
MACHINE = {"m2_friend": {"min_disk": 40, "who": "máy bạn (RTX 5060 Ti 16 GB)"},
           "m3_laptop": {"min_disk": 12, "who": "laptop RTX 4060 Laptop 8 GB VRAM"}}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_ps1(machine: str, pack: str) -> str:
    rows = []
    for name in ("d1_rfs_best.pt", pack, "bdd100k_det_yolo_v2.zip"):
        f = FILES[name]
        rows.append("    @{ name = '%s'; sha = '%s'; bytes = %d; id = '%s'; skip_if = '%s' }"
                    % (name, f["sha256"], f["bytes"], f["id"], f.get("skip_if", "")))
    need = ",\n".join(rows)
    return f"""# D4-7c input fetch for {machine}. ASCII only (Windows PowerShell 5.1 safe).
# For each input: keep <Work>\\in\\<name> if its sha256 matches; else copy a local file with the same name+size+sha256
# from known folders; else download with gdown (Drive id); else print the browser link and FAIL.
param([string]$Work = 'D:\\d4_work', [string]$Search = '')   # -Search 'E:\\x,F:\\y' (comma separated)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$In = Join-Path $Work 'in'
New-Item -ItemType Directory -Force -Path $In | Out-Null
Copy-Item -Path (Join-Path $Root 'in_seed\\*') -Destination $In -Force
$need = @(
{need}
)
$extra = @($Search.Split(',') | ForEach-Object {{ $_.Trim().Trim("'").Trim('"') }} | Where-Object {{ $_ }})
$dirs = $extra + @($In, 'D:\\d4_work\\in', 'D:\\d4_7c_work\\in', 'C:\\d4_work\\in', 'E:\\d4_work\\in',
    (Join-Path $HOME 'Downloads'), 'G:\\My Drive\\ADAS\\jobs\\d4_20261020', 'G:\\My Drive\\ADAS\\jobs\\d4_7c_20261027',
    'G:\\My Drive\\ADAS\\data\\packages', 'D:\\d4_work', 'D:\\')
function Get-Sha([string]$p) {{ (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() }}
function Get-Python {{
    foreach ($c in @('python', 'py')) {{ if (Get-Command $c -ErrorAction SilentlyContinue) {{ return $c }} }}
    return $null
}}
$manifest = [ordered]@{{}}
$fail = @()
foreach ($f in $need) {{
    $dst = Join-Path $In $f.name
    if ($f.skip_if -and (Test-Path -LiteralPath (Join-Path $Work $f.skip_if))) {{
        Write-Host "SKIP $($f.name): already extracted ($($f.skip_if))"; continue
    }}
    $ok = (Test-Path -LiteralPath $dst) -and ((Get-Item -LiteralPath $dst).Length -eq $f.bytes) -and ((Get-Sha $dst) -eq $f.sha)
    if (-not $ok) {{
        foreach ($d in $dirs) {{
            if (-not (Test-Path -LiteralPath $d -ErrorAction SilentlyContinue)) {{ continue }}   # e.g. no G: drive here
            $cand = $d.TrimEnd('\\') + '\\' + $f.name
            if ((Test-Path -LiteralPath $cand) -and ((Get-Item -LiteralPath $cand).Length -eq $f.bytes)) {{
                if ((Get-Sha $cand) -eq $f.sha) {{
                    if ($cand -ne $dst) {{ Write-Host "COPY $cand -> $dst"; Copy-Item -LiteralPath $cand -Destination $dst -Force }}
                    $ok = $true; break
                }}
            }}
        }}
    }}
    if (-not $ok) {{
        $free = (Get-PSDrive ($In.Substring(0, 1))).Free
        if ($free -lt ($f.bytes + 2GB)) {{ $fail += "$($f.name): not enough free space on $($In.Substring(0,2)) ($([math]::Round($free/1GB,1)) GB)"; continue }}
        $py = Get-Python
        if ($py) {{
            & $py -m gdown --version 2>$null | Out-Null
            if ($LASTEXITCODE -ne 0) {{ & $py -m pip install --user gdown }}
            Write-Host "DOWNLOAD $($f.name) (gdown id $($f.id))"
            & $py -m gdown $f.id -O $dst
            $ok = (Test-Path -LiteralPath $dst) -and ((Get-Sha $dst) -eq $f.sha)
        }}
    }}
    if ($ok) {{ Write-Host "OK $($f.name)"; $manifest[$f.name] = $f.sha }}
    else {{ $fail += "$($f.name): download in a browser into $In -> https://drive.google.com/file/d/$($f.id)/view (sha256 $($f.sha))" }}
}}
$doc = [ordered]@{{ schema = 'd4-inputs-v1'; date = '20261027'; files = $manifest }}
($doc | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath (Join-Path $In 'inputs.sha256.json') -Encoding ASCII
if ($fail.Count) {{ $fail | ForEach-Object {{ Write-Host "MISSING $_" }}; Write-Host 'FETCH FAIL'; exit 2 }}
Write-Host 'FETCH PASS'
"""


def readme(machine: str, pack: str, job_ids: list[str], job_folder_id: str) -> str:
    m = MACHINE[machine]
    jobs = ", ".join(f"`{j}`" for j in job_ids)
    link = DRIVE_JOB.format(job_folder_id)
    return f"""# D4-7c — {m['who']} (`{machine}`)

Việc: train {len(job_ids)} job {jobs} rồi gửi kết quả về. Mỗi job ≈ 4 h (5060 Ti) / 6–8 h (4060 laptop).
Thiết kế và luật quyết định đã chốt trước khi train (repo: `docs/reports/review2/d4_7c_preregistration.md`).
Job nằm trong `code\\Phân chia\\Integration_Triet_Khang\\docker\\d4-train\\jobs_7c.json`: mỗi job = recipe D4 mask-on
+ chỉ train 7 lớp (`classes [0,1,2,3,4,6,7]`); đầu ra model vẫn 10 lớp, thứ tự lớp không đổi.

## Luật cấm
- Không sửa `jobs_7c.json`, recipe, code. Không đổi hyperparameter. Batch chỉ tự giảm khi CUDA OOM (script tự làm, tự ghi).
- Không mở ảnh trong `in\\`, `data\\`, `out\\`. Không gửi ảnh đi đâu.
- Hỏi người trước khi cài phần mềm hệ thống (driver, Docker, WSL). Được tự `pip install --user gdown`.
- Không xoá thư mục `data\\` hay `out\\` cũ. Gặp lỗi: dừng, chép nguyên dòng lỗi gửi người.

## Bước 0 — chuẩn bị
1. Giải nén zip này vào đường dẫn NGẮN, ví dụ `D:\\d4_7c\\` (tránh lỗi đường dẫn dài). Mở PowerShell tại
   `D:\\d4_7c\\d4_7c_{machine}`.
2. `nvidia-smi` chạy được. `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi` in bảng GPU.
   Không được thì dừng, hỏi người.
3. Chọn thư mục làm việc `$W`: dùng `D:\\d4_work` nếu đã có (dùng lại BDD đã giải nén), không thì `D:\\d4_7c_work`.
   Ổ chứa `$W` cần ≥ {m['min_disk']} GB trống; ổ chứa ổ đĩa Docker (thường C:) cần ≥ 15 GB trống để build image.
   Thiếu chỗ: dừng, báo người (không tự xoá gì).
```powershell
$W = 'D:\\d4_work'   # hoặc 'D:\\d4_7c_work'
$R = (Get-ChildItem .\\code -Recurse -Filter run_jobs.ps1 | Select-Object -First 1).FullName
Get-PSDrive C, D
```

## Bước 1 — lấy dữ liệu (tự dùng file có sẵn, thiếu mới tải)
```powershell
powershell -ExecutionPolicy Bypass -File .\\fetch_inputs.ps1 -Work $W
```
Cần dòng `FETCH PASS`. Script kiểm sha256 từng file: `d1_rfs_best.pt`, `{pack}`, `bdd100k_det_yolo_v2.zip`
(bỏ qua BDD nếu `$W\\data\\bdd100k_det_yolo\\data_container.yaml` đã có). `FETCH FAIL`: làm theo dòng `MISSING`
(tải bằng trình duyệt vào `$W\\in\\` rồi chạy lại đúng lệnh). Folder Drive: {link}

## Bước 2 — build, preflight, setup, smoke
```powershell
powershell -ExecutionPolicy Bypass -File $R -Machine {machine} -JobsFile jobs_7c.json -Work $W -MinDiskGB {m['min_disk']} -Step all
```
Cần thấy: `PREFLIGHT PASS`, dòng setup (`bdd already set up` hoặc đường dẫn `data_container.yaml`), đường dẫn
`/data/d4_pack` (hoặc `already set up`), `SMOKE ok=true`, `DONE step all`.
- `refusing to overwrite /data/d4_pack`: `$W` đang có pack KHÁC. Đổi `$W` sang thư mục mới (`D:\\d4_7c_work`), làm lại từ Bước 1.

## Bước 3 — train
```powershell
powershell -ExecutionPolicy Bypass -File $R -Machine {machine} -JobsFile jobs_7c.json -Work $W -MinDiskGB {m['min_disk']} -Step run
```
- Chạy lần lượt {jobs}. Bị ngắt (mất điện, tắt máy): chạy lại đúng lệnh, tự resume từ `last.pt`.
- `refuse job ...: pack index sha ...`: sai pack → đổi `$W` mới, làm lại từ Bước 1. Không sửa jobs file.
- Xong mỗi job có `$W\\out\\results\\<job>\\result.json`.

## Bước 4 — gửi kết quả
```powershell
foreach ($j in @({", ".join(repr(j) for j in job_ids)})) {{
  Compress-Archive -Path "$W\\out\\results\\$j\\*" -DestinationPath "$W\\out\\{machine}_$j.zip" -Force }}
Compress-Archive -Path "$W\\logs\\*" -DestinationPath "$W\\out\\{machine}_logs.zip" -Force
```
Nhờ người upload các file `{machine}_*.zip` lên Drive `ADAS/jobs/d4_7c_20261027/results/{machine}/` ({link}).
Không upload ảnh, dataset, zip pack.

## Báo cáo cho Quân (chép đúng từ log)
```
machine: {machine}
FETCH: <PASS/FAIL>   PREFLIGHT: <PASS/FAIL>   SMOKE ok: <true/false>
GPU: <tên GPU, VRAM>
job <id>: result.json có? <có/không> | overrides: <{{}} hoặc batch ...> | train_wall_s: <số> | dataset_pack_sha256: <8 ký tự đầu>
```
`dataset_pack_sha256` phải bắt đầu bằng `bc909ee2`.
"""


def code_snapshot(zf: zipfile.ZipFile, root: str, machine: str, job_ids: list[str]) -> str:
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain", "--", "src", "Phân chia/Integration_Triet_Khang"],
                                    text=True).strip()
    if dirty:
        raise SystemExit("commit first; uncommitted changes under src/ or Integration_Triet_Khang/:\n" + dirty)
    tar = subprocess.check_output(["git", "-C", str(REPO), "archive", "--format=tar", "HEAD", "src",
                                   "Phân chia/Integration_Triet_Khang", ".dockerignore"])
    machine_rel = f"{D4_REL}/THIS_D4_MACHINE.json"
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        for m in t.getmembers():
            if m.isfile() and m.name != machine_rel:
                zf.writestr(f"{root}/code/{m.name}", t.extractfile(m).read())
    zf.writestr(f"{root}/code/{machine_rel}", json.dumps({"machine": machine, "branch": None, "jobs": job_ids}, indent=2) + "\n")
    zf.writestr(f"{root}/code/GIT_COMMIT.txt", commit + "\n")
    return commit


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True, choices=sorted(MACHINE))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pack-v1-id", default=None)
    ap.add_argument("--job-folder-id", required=True)
    a = ap.parse_args()
    if a.pack_v1_id:
        FILES["d4_pack_v1.zip"]["id"] = a.pack_v1_id
    pack = JOBS["machines"][a.machine]["pack"]["name"]
    if FILES[pack]["sha256"] != JOBS["machines"][a.machine]["pack"]["sha256"] or not FILES[pack]["id"]:
        raise SystemExit(f"pack {pack}: sha differs from jobs_7c.json or Drive id missing")
    job_ids = [j["id"] for j in JOBS["jobs"] if j["machine"] == a.machine]
    root = f"d4_7c_{a.machine}"
    a.out.mkdir(parents=True, exist_ok=True)
    zpath = a.out / f"{root}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        commit = code_snapshot(zf, root, a.machine, job_ids)
        zf.writestr(f"{root}/README_AGENT.md", readme(a.machine, pack, job_ids, a.job_folder_id))
        zf.writestr(f"{root}/fetch_inputs.ps1", fetch_ps1(a.machine, pack).encode("ascii"))
        for name in ("bdd100k_det_yolo_v2.zip.sha256.json", f"{pack}.sha256.json"):
            side = json.loads(SIDECARS[name].read_text(encoding="utf-8"))
            if side["sha256"] != FILES[name[: -len(".sha256.json")]]["sha256"]:
                raise SystemExit(f"sidecar {name} sha differs")
            zf.writestr(f"{root}/in_seed/{name}", SIDECARS[name].read_bytes())
    digest = sha256(zpath.read_bytes())
    (a.out / f"{root}.zip.sha256.json").write_text(json.dumps(
        {"zip": zpath.name, "bytes": zpath.stat().st_size, "sha256": digest, "git_commit": commit, "jobs": job_ids,
         "pack": pack}, indent=1) + "\n", encoding="utf-8")
    print(zpath, zpath.stat().st_size, digest[:12], "commit", commit[:12], "jobs", job_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
