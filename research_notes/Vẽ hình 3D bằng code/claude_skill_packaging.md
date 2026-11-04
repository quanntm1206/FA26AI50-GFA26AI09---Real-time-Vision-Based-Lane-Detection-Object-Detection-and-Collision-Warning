# Packaging a reusable Claude Agent Skill for code-drawn scientific figures (format, .zip install, runtime, best practices), as of Nov 2026

Research date: 2026-11-04. Primary sources are Anthropic's platform docs (platform.claude.com, where docs.claude.com now redirects), the Claude Help Center (support.claude.com), the Claude Code docs (code.claude.com), the Anthropic engineering blog, and the raw files of github.com/anthropics/skills. I also read the `skill-creator` skill's own validator and packager scripts (`scripts/quick_validate.py`, `scripts/package_skill.py`) from a locally synced copy of Anthropic's skill-creator skill. They are Anthropic-authored code and show which rules are enforced at upload time. The hosts agentskills.io, cairosvg.org and matplotlib.org could not be reached from this research session because of network allowlisting, so the claims that would have come from them are either sourced elsewhere or listed as gaps.

## 1. SKILL.md format: frontmatter fields, limits, triggering, body length, progressive disclosure

### Takeaway
A skill is a folder whose `SKILL.md` starts with YAML frontmatter. Two fields are required: `name` (≤64 characters, lowercase letters, digits and hyphens only, and it must not contain "anthropic" or "claude") and `description` (non-empty, ≤1,024 characters, no XML tags or angle brackets). For claude.ai and API uploads, the only frontmatter keys accepted are `name`, `description`, `license`, `compatibility`, `metadata` and `allowed-tools`. Any other key is a hard error on upload. The description is the only trigger. Keep the body under 500 lines (about 5k tokens) and move the rest into one level of `references/`, `scripts/` and `assets/` files.

### Cited Findings
**Required fields and limits**
- `name`: max 64 characters, "only lowercase letters, numbers, and hyphens", no XML tags, and must not contain the reserved words `anthropic` or `claude`. `description`: non-empty, max 1,024 characters, no XML tags. — [Agent Skills overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview); repeated in [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices) and [Skills API guide](https://platform.claude.com/docs/en/build-with-claude/skills-guide)
- Anthropic's own validator (skill-creator `quick_validate.py`) is stricter than the prose docs. It rejects names that start or end with `-` or contain `--`, and descriptions that contain `<` or `>`. It allows only the frontmatter keys `{name, description, license, allowed-tools, metadata, compatibility}` and limits `compatibility` to 500 characters. — skill-creator `scripts/quick_validate.py` (Anthropic skill-creator skill, also published at [github.com/anthropics/skills](https://github.com/anthropics/skills))
- "Outside Claude Code (claude.ai uploads, the Skills API), only `name`, `description`, `license`, `compatibility`, `metadata`, and `allowed-tools` are allowed. Other keys cause a hard error on upload." — [Claude Code: Skills](https://code.claude.com/docs/en/skills)
- **Conflict on description length:** the Help Center article on creating skills gives a 200-character limit for `description` and also lists an optional `dependencies` field (e.g. `python>=3.8, pandas>=1.5.0`). — [Help Center: How to create custom Skills](https://support.claude.com/en/articles/12512198-creating-custom-skills). This contradicts the platform docs (1,024 characters, and `dependencies` is not an allowed key) — [Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview), [Claude Code: Skills](https://code.claude.com/docs/en/skills). The same Help Center article is internally inconsistent: it says YAML frontmatter is required, yet its example uses a "## Metadata" heading.
- The Help Center says the skill folder name should match the skill's name, and lists "a folder name that doesn't match the skill name" as a common reason uploads fail. — [Help Center: How to create custom Skills](https://support.claude.com/en/articles/12512198-creating-custom-skills); [Help Center: Using Skills in Claude](https://support.claude.com/en/articles/12512180-using-skills-in-claude)

**Optional fields**
- Portable optional fields: `license` (Anthropic examples use `license: Complete terms in LICENSE.txt`), `compatibility` (required tools or dependencies, "rarely needed"), `metadata`, `allowed-tools`. — [canvas-design SKILL.md](https://raw.githubusercontent.com/anthropics/skills/main/skills/canvas-design/SKILL.md); skill-creator SKILL.md and `quick_validate.py`
- Claude Code also accepts `when_to_use`, `argument-hint`, `arguments`, `disable-model-invocation`, `user-invocable`, `disallowed-tools`, `model`, `effort`, `context: fork`, `agent`, `background`, `hooks`, `paths` and `shell`. Claude Code ignores unrecognized fields without an error, and it treats `metadata`, `license` and `compatibility` as informational only. — [Claude Code: Skills](https://code.claude.com/docs/en/skills)
- In Claude Code, `name` defaults to the directory name. If `description` is omitted, Claude Code uses the first non-empty line of the body. — [Claude Code: Skills](https://code.claude.com/docs/en/skills)

**How the description triggers the skill**
- Only the metadata is loaded at startup (about 100 tokens per skill). "The `description` is what Claude matches your request against when determining whether to trigger the Skill, so it must say both what the Skill does and when to use it." — [Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
- Write the description in third person ("Processes Excel files…", not "I can help…"), because it is injected into the system prompt. Be specific and include key terms and triggers. Claude may be choosing among "potentially 100+ available Skills". — [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)
- Skill-creator says Claude tends to "undertrigger" skills, so it recommends making descriptions "a little bit 'pushy'", e.g. "Make sure to use this skill whenever the user mentions …, even if they don't explicitly ask for …". It also says all "when to use" information belongs in the description, not the body. — skill-creator SKILL.md ([anthropics/skills](https://github.com/anthropics/skills))
- Simple one-step requests may not trigger a skill even when the description matches, because "Claude only consults skills for tasks it can't easily handle on its own". — skill-creator SKILL.md
- In Claude Code, the combined `description` + `when_to_use` text is truncated at 1,536 characters in the skill listing, so put the key use case first. — [Claude Code: Skills](https://code.claude.com/docs/en/skills)

**Body length and progressive disclosure**
- Three loading levels: L1 metadata, always loaded, about 100 tokens. L2 the SKILL.md body, loaded on trigger, "Under 5k tokens". L3+ bundled files, which cost nothing until accessed. Scripts run through bash, and only their output enters context. — [Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
- "Keep the `SKILL.md` body under 500 lines for optimal performance". Keep references one level deep from SKILL.md, because nested references may be only partially read (e.g. with `head -100`). Reference files longer than 100 lines should start with a table of contents. — [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices). Skill-creator puts the table-of-contents threshold at more than 300 lines. — skill-creator SKILL.md
- Folder convention: `scripts/` holds "Executable code for deterministic/repetitive tasks", `references/` holds "Docs loaded into context as needed", and `assets/` holds "Files used in output (templates, icons, fonts)". — skill-creator SKILL.md
- Use forward slashes in all paths (`scripts/helper.py`), even on Windows. Name files descriptively. Say explicitly whether Claude should *run* a script or *read* it as reference. — [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)
- A skill must contain exactly one `SKILL.md`. "The Skills API and claude.ai reject multiple on upload (only Claude Code's filesystem loads nested skills)." Supporting docs should use other names (e.g. `references/<topic>.md`). — skill-creator `quick_validate.py`

### Inferences
- For a figures skill, a safe frontmatter that works on every surface could be:
  `name: drawing-scientific-figures` (gerund naming is recommended), a third-person, somewhat pushy description of 300–900 characters that names the triggers ("3D diagram", "schematic", "figure for paper", "matplotlib", "SVG", "vector PDF", "camera/sensor geometry", "plot surface"), and `license` / `compatibility` (e.g. "Requires Python 3 with matplotlib and numpy; optional cairosvg"). Do not add a `dependencies:` key, because platform-doc rules reject unknown keys on upload.
- To satisfy both the 200-character Help Center limit and the 1,024-character platform limit, put the essential triggers in the first ~200 characters. This is a hedge, because it is unclear which limit claude.ai's upload validator enforces today.

### Gaps
- The exact description limit enforced by the claude.ai upload UI could not be verified. The Help Center says 200 characters, while the platform docs and Anthropic's validator say 1,024. Test by uploading.
- The agentskills.io open specification could not be fetched from this session (domain not allowlisted), so I could not cross-check the open standard's field list.

## 2. Packaging for claude.ai upload; Claude Code and API; personal vs org-wide; cross-device

### Takeaway
Zip the skill **folder** so that the folder itself is the archive root: `my-skill.zip → my-skill/SKILL.md …`. Do not put loose files at the zip root. Upload it in claude.ai under **Customize > Skills → "+" → Create skill → Upload a skill**. Code execution must be enabled. The API limit is 30 MB uncompressed, and claude.ai publishes no size limit. Skills live on your claude.ai account, so they follow you to any device signed into claude.ai. Claude Code (v2.1.273+) can sync them one-way from the account. Skills on claude.ai, the API and Claude Code do not otherwise sync with each other.

### Cited Findings
**Zip structure**
- "Zip the folder so it is the root of the archive. Files should not sit loose at the ZIP root." The correct layout is `my-skill.zip` containing `my-skill/` with the skill file and resources inside. — [Help Center: How to create custom Skills](https://support.claude.com/en/articles/12512198-creating-custom-skills)
- API: "Must include a `SKILL.md` file at the upload root (or at the top of a single enclosing folder)". Example: `zip -r financial_skill.zip financial_skill/`. — [Skills API guide](https://platform.claude.com/docs/en/build-with-claude/skills-guide). The API therefore accepts either layout, while the claude.ai Help Center asks for the folder at the root.
- Anthropic's packager writes a `.skill` file, which is a ZIP_DEFLATED zip whose entries are named relative to the skill's *parent* directory, so `<skill-folder>/...` is the root entry. It excludes `__pycache__`, `node_modules`, `*.pyc`, `.DS_Store` and a root-level `evals/` directory. — skill-creator `scripts/package_skill.py`
- Common upload failures: the zip "exceeds size limits", the folder name doesn't match the skill name, the skill file is missing, or the name or description contains invalid characters. — [Help Center: Using Skills in Claude](https://support.claude.com/en/articles/12512180-using-skills-in-claude)

**Size limits**
- API: "Total upload size must be under 30 MB (uncompressed)". Up to 20 skills per request's `container` parameter. A new version is a full snapshot, and its `name` must match the existing skill's. — [Skills API guide](https://platform.claude.com/docs/en/build-with-claude/skills-guide)
- claude.ai: the Help Center articles give no numeric size or file-count limit. — [Using Skills](https://support.claude.com/en/articles/12512180-using-skills-in-claude), [Creating custom Skills](https://support.claude.com/en/articles/12512198-creating-custom-skills). The separate per-file upload/download limit in claude.ai chats is 30 MB. — [Help Center: Create and edit files](https://support.claude.com/en/articles/12111783-create-and-edit-files-with-claude)

**Where to upload and what to enable**
- Upload steps: Customize > Skills (claude.ai/customize/skills) → "+" → "+ Create skill" → "Upload a skill" → choose the ZIP, then toggle the skill on. — [Help Center: Using Skills in Claude](https://support.claude.com/en/articles/12512180-using-skills-in-claude)
- Prerequisite: code execution. On individual plans, turn on Settings > Capabilities > "Code execution and file creation" (called "Create and edit files" in the new layout). On Team/Enterprise, an owner enables code execution and Skills under Organization settings > Plugins & skills > Policy. Team has these on by default, while Enterprise owners must turn them on. — [Help Center: Using Skills](https://support.claude.com/en/articles/12512180-using-skills-in-claude)
- Plans: the Help Center says Free, Pro, Max, Ultra, Team and Enterprise. — [Using Skills](https://support.claude.com/en/articles/12512180-using-skills-in-claude). The platform overview says custom skills are uploaded "through Settings > Features" on "Pro, Max, Ultra, Team, and Enterprise plans". — [Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview). **Conflict** on the menu path and on Free-plan availability. The Help Center appears newer.
- When skill-creator runs inside claude.ai or Cowork, it can hand the user a `.skill` file card with a **"Save skill"** button that installs the skill into their profile (if the org allows skill creation). This is an alternative to uploading a zip by hand. — skill-creator SKILL.md

**Personal vs org-wide**
- Platform docs: on claude.ai, custom skills are "individual to each user. They are not shared organization-wide and cannot be centrally managed by admins." On the API, uploaded skills are workspace-wide. In Claude Code they are personal (`~/.claude/skills/`) or per-project (`.claude/skills/`), and can also be shared through plugins. — [Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
- **Contradicted by** the Help Center, which describes org features: owners can provision skills for the whole organization (shown with a team indicator), a "Skill sharing" toggle (on by default for Team), "Share with groups" (Enterprise only), "Publish to org" with optional review, and Enterprise security scanning. Shared skills are view-only. — [Help Center: Using Skills](https://support.claude.com/en/articles/12512180-using-skills-in-claude). The platform overview itself mentions Enterprise "Skill content scanning for custom Skills uploaded in claude.ai". — [Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)

**Cross-surface and cross-device**
- "Custom Skills do not sync across surfaces." Skills uploaded to claude.ai must be uploaded to the API separately, and Claude Code skills are filesystem-based and separate. — [Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
- But: "Claude Code syncs skills from your account when a session starts, checks for changes about every 10 minutes, and requires v2.1.273 or later." The sync is one-way. It does not run when Claude Code uses an API key or a cloud provider such as Bedrock. Turn it off with `syncClaudeAiSkills: false`. — [Help Center: Using Skills](https://support.claude.com/en/articles/12512180-using-skills-in-claude). This is newer than, and partly overrides, the "no sync" statement above.
- Claude Code locations: personal `~/.claude/skills/<name>/SKILL.md` ("All projects on this machine (not Cowork or cloud sessions)"), project `.claude/skills/<name>/SKILL.md`, plugin `<plugin>/skills/<name>/SKILL.md`, and enterprise managed directory. Precedence: enterprise > personal > project. — [Claude Code: Skills](https://code.claude.com/docs/en/skills)
- Claude Code on Windows: `shell: bash` needs Git Bash, and `shell: powershell` is the default on Windows without Git Bash. Use `${CLAUDE_SKILL_DIR}` for paths that must resolve the same way regardless of the working directory. — [Claude Code: Skills](https://code.claude.com/docs/en/skills)
- API usage: list `skill_ids` in the `container` parameter and include the code execution tool. — [Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)

### Inferences
- On Windows, `~/.claude/skills` most likely resolves to `%USERPROFILE%\.claude\skills\<skill-name>\SKILL.md`. The docs write `~` without spelling out the Windows path, so this is inferred, not quoted. Inside SKILL.md, always reference files with forward slashes or `${CLAUDE_SKILL_DIR}/scripts/...`.
- "Use across devices" path: upload the zip once to claude.ai. It is tied to the account, so it shows up on web, desktop and mobile sessions of that account. Desktop/mobile sync behavior is not stated explicitly, though. For Claude Code, either rely on account sync (v2.1.273+, claude.ai login, not an API key) or copy or git-clone the same folder into `~/.claude/skills/`. Keep one source folder and generate the zip from it with a script similar to `package_skill.py`.
- One codebase can serve all three surfaces if the frontmatter uses only the six allowed keys and there is exactly one SKILL.md.

### Gaps
- No official numeric zip size or file-count limit for claude.ai uploads was found. The API's 30 MB uncompressed limit is the best guide.
- I found no explicit statement that claude.ai skills appear in the mobile and desktop apps. Account-level storage suggests they do, but this is unverified.
- It is unclear whether claude.ai accepts SKILL.md at the zip root (no enclosing folder), as the API does. The Help Center says not to do this.

## 3. Execution environment: preinstalled packages, pip and network, LaTeX/cairo/Blender, bundling scripts

### Takeaway
The API container is documented: Python 3.11, x86_64 Linux, 1 CPU, 5 GiB RAM, 5 GiB disk, **no network and no pip**. Preinstalled packages include numpy, scipy, pandas, sympy, **matplotlib**, seaborn, pillow and **reportlab[pycairo]**. No LaTeX, Blender, cairosvg or plotly is listed. The claude.ai sandbox has no published package list. Its network ranges from off to package-managers-only (the default on individual plans) to all domains, depending on settings. The skill should therefore run on **matplotlib + numpy alone** and treat everything else as optional, with try/except fallbacks.

### Cited Findings
- API code execution container: Python 3.11, Linux, x86_64. 5 GiB RAM, 5 GiB workspace disk, 1 CPU. Internet access "Completely disabled". Containers expire 30 days after creation. — [Code execution tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/code-execution-tool)
- Preinstalled on the API: "Data science: pandas, numpy, scipy, scikit-learn, statsmodels. Visualization: matplotlib, seaborn. File processing: pyarrow, openpyxl, xlsxwriter, xlrd, pillow, python-pptx, python-docx, pypdf, pdfplumber, pypdfium2, pdf2image, pdfkit, tabula-py, reportlab[pycairo], Img2pdf. Math: sympy, mpmath. Utilities: tqdm, python-dateutil, pytz, joblib". CLI tools: unzip, unrar, 7zip, bc, rg, fd, sqlite. "Claude can't download or install additional packages at runtime". — [Code execution tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/code-execution-tool)
- Skills on the API: "no network access and no runtime package installation". claude.ai: "Varying network access: Depending on user/admin settings, Skills might have full, partial, or no network access." Claude Code: full network, and "Global package installation discouraged". — [Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
- claude.ai "Can install packages from npm and PyPI and pull from GitHub repositories". Skills should "List required packages in your `SKILL.md` and verify they're available". — [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)
- claude.ai network options: Off (pre-installed packages only), "Package managers only (default)", package managers plus allowlisted domains, or All domains. Allowed package managers include pip/PyPI, npm, Yarn, crates.io, Ubuntu archives and GitHub. Free/Pro/Max/Ultra: on by default with egress to approved sources. New Enterprise orgs: egress off by default. Team: the article contradicts itself. The article gives no full library list. — [Help Center: Create and edit files](https://support.claude.com/en/articles/12111783-create-and-edit-files-with-claude)
- Anthropic's own visual skills avoid heavy native dependencies. `algorithmic-art` produces a single self-contained HTML artifact using p5.js 1.7.0 from cdnjs, with a `templates/viewer.html` starting point and seeded randomness for reproducibility. `canvas-design` outputs only .md, .pdf and .png, names no specific library, and uses a bundled `./canvas-fonts` directory for typography. — [algorithmic-art SKILL.md](https://raw.githubusercontent.com/anthropics/skills/main/skills/algorithmic-art/SKILL.md), [canvas-design SKILL.md](https://raw.githubusercontent.com/anthropics/skills/main/skills/canvas-design/SKILL.md)
- Bundled scripts are executed via bash, and "the script's code never loads into the context window". Scripts should "Solve, don't defer": handle errors explicitly and document constants. — [Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview), [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)
- Local check (this research session's Claude Code cloud container, **not** the claude.ai sandbox): matplotlib 3.11.2 with the Agg backend rendered an `mplot3d` `plot_surface` figure with a mathtext title (`$z=e^{-(x^2+y^2)}$`) and saved PNG, PDF and SVG successfully. `latex`, `dvipng`, `gs`, `rsvg-convert` and `inkscape` were all absent, which shows mathtext and the PDF/SVG backends need no TeX or external binaries. — empirical test run on 2026-11-04 in this session

### Inferences
- Design rule: the core path should import only `matplotlib` (Agg), `numpy` and the standard library. Never set `text.usetex=True`. Use mathtext (`$...$`) for equations, because no TeX Live is documented on any Anthropic sandbox. Treat Blender, POV-Ray, LaTeX/TikZ compilation, Inkscape and plotly/kaleido as unavailable.
- Put helper code in `scripts/` (e.g. `scripts/fig3d.py` with reusable primitives such as camera frustum, axes triads, arrows in 3D and `save_all(fig, stem)` writing PDF+SVG+PNG). Have SKILL.md say "Run/import `scripts/fig3d.py`". Reference it via a relative path or `${CLAUDE_SKILL_DIR}` in Claude Code. Use `sys.path.insert` relative to `__file__` so the scripts work from any working directory.
- Add a `scripts/check_env.py` that reports which optional packages are present (cairosvg, svglib, plotly, LaTeX binary), so Claude picks the fallback path deterministically instead of guessing.
- Bundle fonts in `assets/` if specific typography matters, following the canvas-fonts pattern. A matplotlib rcParams file or `style.mplstyle` can also go in `assets/`.
- Keep within 1 CPU and 5 GiB: avoid huge meshes (e.g. stay well under about 200×200 surface grids for vector output, since SVG/PDF size grows with the polygon count). The 30 MB per-file chat download limit on claude.ai also argues for `rasterized=True` on dense surfaces inside a vector figure.

### Gaps
- No official list of preinstalled packages for the **claude.ai** sandbox was found. The Help Center article lists none, and a web search turned up nothing authoritative. The skill should probe at runtime (`pip list`, `which latex`) rather than assume parity with the API container.
- Whether the claude.ai sandbox has system libcairo (needed by cairosvg) is unknown. The API container ships `reportlab[pycairo]`, which implies libcairo is present there, but that is an inference.

## 4. Best practices from Anthropic (structure, testing, evals)

### Takeaway
Anthropic's guidance is to build evals first (at least three scenarios with a baseline), keep SKILL.md concise and assume Claude is smart, give a default approach plus one escape hatch rather than many options, use checklists and validate-fix-repeat loops, test across Haiku/Sonnet/Opus, and iterate by watching how a fresh Claude uses the skill. Skill-creator automates with-skill vs baseline runs, grading and description optimization.

### Cited Findings
- "Create evaluations BEFORE writing extensive documentation." Workflow: identify gaps without the skill → build three scenarios → baseline → minimal instructions → iterate. Example eval JSON: `{skills, query, files, expected_behavior[]}`. "There is not currently a built-in way to run these evaluations." — [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)
- Checklist items include: description is specific and covers both what and when; body under 500 lines; references one level deep; no time-sensitive information; consistent terminology; scripts handle errors; no "voodoo constants"; required packages listed and verified; forward slashes only; validation steps; at least three evals; tested with Haiku, Sonnet and Opus. — [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)
- Avoid offering too many options: "Provide a default (with escape hatch)". Match degrees of freedom to how fragile the task is: low freedom means exact script commands, high freedom means heuristics. — [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)
- "Use visual analysis": when output can be rendered as images, have Claude look at them, which supports a render → view PNG → fix loop. Use the "plan-validate-execute" pattern with verifiable intermediate outputs. — [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)
- Claude A / Claude B iteration: one instance writes the skill, a fresh instance tests it, and you watch for unexpected exploration paths, missed links and ignored files. — [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)
- Blog: "Identify specific gaps in your agents' capabilities by running them on representative tasks". "Pay special attention to the `name` and `description`". "If it goes off track… ask it to self-reflect". "It should be clear whether Claude should run scripts directly or read them into context as reference." "Progressive disclosure is the core design principle". Install only from trusted sources. — [Engineering blog: Equipping agents for the real world with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)
- Skill-creator workflow: for each test case, spawn with-skill and baseline runs in the same turn, grade assertions into `grading.json` (fields `text`, `passed`, `evidence`), aggregate into `benchmark.json` (pass rate, time, tokens), generate the HTML review viewer before self-evaluating, and bundle any helper script that test runs keep rewriting (e.g. a repeated `build_chart.py` → move it to `scripts/`). Description optimization (`run_loop.py`: 60/40 train/test split, 3 runs per query, up to 5 iterations) needs the `claude -p` CLI, so it is Claude Code only and skipped on claude.ai. — skill-creator SKILL.md ([anthropics/skills](https://github.com/anthropics/skills))
- The Help Center's testing advice: before upload, check clarity, that the description matches intended use, that referenced files exist, and that example prompts trigger the skill. After upload, try several prompts, review Claude's thinking to confirm the skill loaded, and revise the description. Test after each significant change. — [Help Center: Creating custom Skills](https://support.claude.com/en/articles/12512198-creating-custom-skills)
- Security: audit all bundled files, and treat skills that fetch external URLs as risky. — [Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
- Avoid time-sensitive statements, and use an "Old patterns" section for deprecated material. — [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)

### Inferences
- Suggested layout for the figure skill:
  ```
  drawing-scientific-figures/
  ├── SKILL.md                 (<500 lines: workflow checklist, default = matplotlib, links below)
  ├── references/
  │   ├── style_guide.md       (journal sizes, fonts, colour-blind palettes, line widths)
  │   ├── 3d_recipes.md        (mplot3d patterns: frustum, coordinate frames, occlusion caveats; TOC at top)
  │   └── svg_handwritten.md   (pure-Python SVG writing fallback)
  ├── scripts/
  │   ├── fig3d.py             (helpers; import or run)
  │   ├── export.py            (save PDF+SVG+PNG; optional SVG→PDF via cairosvg if present)
  │   └── check_env.py         (probe optional deps)
  ├── assets/
  │   ├── paper.mplstyle
  │   └── fonts/ (optional)
  └── LICENSE.txt
  ```
  Keep `evals/` at the skill root during development. The Anthropic packager excludes it from the zip.
- Build a render → look at PNG → fix overlap/clipping loop into SKILL.md, matching canvas-design's "nothing falls off the page and nothing overlaps" second pass and the docs' "use visual analysis" advice.
- Write at least three evals (e.g. "3D camera-LiDAR extrinsics diagram", "surface plot with labelled axes for IEEE single column", "block diagram as vector PDF") with checkable assertions: files exist, PDF is vector (size or text check), no `usetex`, dimensions match the column width.

### Gaps
- I could not open the anthropics/skills repo tree through the GitHub API in this session (access not enabled). Only the raw SKILL.md files of algorithmic-art and canvas-design were read, so their full folder contents (e.g. canvas-design's fonts list, algorithmic-art templates) were not inspected.

## 5. SVG → PDF/PNG without external binaries: most portable approach

### Takeaway
The most portable approach is to **skip SVG→PDF conversion** and have matplotlib write PDF, SVG and PNG directly from the same figure. Those backends are built in, need no binaries, and are preinstalled on the API sandbox. If hand-written SVG is unavoidable, CairoSVG needs the system **libcairo** through cairocffi, and svglib needs reportlab and lxml. Neither is listed as preinstalled on the API, and no pip is available there. Treat both as optional, with matplotlib as the fallback.

### Cited Findings
- matplotlib and pillow are preinstalled on the API container. reportlab is installed with the `[pycairo]` extra. cairosvg, svglib, cairocffi and lxml are **not** in the documented list. — [Code execution tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/code-execution-tool)
- CairoSVG 2.9.1 (PyPI): "an SVG converter based on Cairo. It can export SVG files to PDF, EPS, PS, and PNG files". Requires Python ≥3.10 and depends on `cairocffi`, `cssselect2`, `defusedxml`, `pillow` and `tinycss2`. cairocffi is "cffi-based cairo bindings for Python", so the native libcairo shared library must be present at runtime. — [PyPI CairoSVG JSON](https://pypi.org/pypi/CairoSVG/json), [PyPI cairocffi JSON](https://pypi.org/pypi/cairocffi/json)
- svglib 2.3.3 (PyPI) depends on `cssselect2`, `lxml>=6.0.0`, `pillow`, `reportlab>=4.4.3` and `tinycss2`, plus `rlpycairo` for the bitmaps extra. It converts SVG to reportlab drawings and so to PDF, and its PNG output goes through the cairo-based renderer. — [PyPI svglib JSON](https://pypi.org/pypi/svglib/json)
- Local check (Claude Code cloud container, not claude.ai): matplotlib saved the same 3D figure as PNG (≈91 KB at 150 dpi), PDF (≈35 KB) and SVG (≈162 KB) with no TeX, Ghostscript, rsvg-convert or Inkscape present. — empirical test run on 2026-11-04 in this session

### Inferences
- Ranking by portability across claude.ai, API, Claude Code on Windows and Linux:
  1. **matplotlib → `savefig('x.pdf'|'x.svg'|'x.png')`**: works everywhere matplotlib exists. The PDF and SVG backends are pure Python and PNG uses the bundled Agg. Use this as the default.
  2. **Pure-Python SVG writing** (string templates or `xml.etree`) for diagrams matplotlib handles awkwardly. It needs zero dependencies, but you only get SVG. To get PDF/PNG, either re-draw with matplotlib primitives (`patches`, `Line2D`, `text`) or try the optional converter.
  3. **cairosvg (optional)**: `try: import cairosvg` and otherwise fall back. On claude.ai with package-manager egress, `pip install cairosvg` may succeed, but it still needs libcairo. On Windows Claude Code, libcairo is usually missing (a common pain point, not verified here).
  4. **svglib + reportlab** for SVG→PDF. reportlab is preinstalled on the API, but svglib and lxml are not, so this needs pip.
  5. External binaries (Inkscape, rsvg-convert, LaTeX/TikZ, Blender): do not depend on them.
- For 3D specifically: mplot3d uses a painter's-algorithm depth sort, which can produce wrong occlusion for intersecting surfaces. A "3d_recipes" reference file should warn about this and suggest splitting surfaces or computing projections manually with numpy, then drawing 2D polygons in z-order. This comes from general matplotlib knowledge, not a fetched source; matplotlib.org was unreachable.
- Pillow (preinstalled) can post-process PNGs (crop, montage), but it cannot rasterize SVG.

### Gaps
- matplotlib's official backend table (matplotlib.org) could not be fetched in this session, so the claims that the PDF and SVG backends need no external dependencies rest on the empirical test and general knowledge, not a cited doc page.
- Whether libcairo exists in the claude.ai sandbox, which would decide whether `pip install cairosvg` there actually works, remains unverified.
