# Kiro spec — amendment 26 default change: interactive lead = geo_hold

Repo: E:\wt_app_test (branch app/exp-test-20261110). Edit ONLY the 3 files below. Do not build, do not run gradle, do not commit.

Base dir: apps/android/app/src

## 1. proto/java/com/fa26ai71/adas/proto/AppDefaults.kt
- Add, right after `const val TTC_GATE = TtcGate.MODE_ON40`, a KDoc + constant:
  ```kotlin
  /**
   * amendment 26 (G7): lead selection without an ego lane = geo_hold. ABBA G7 (A1,B1,B2,A2, 2026-11-23, battery) PASS all
   * amendment-10 gates: lead_agree vs PC 0.766 -> 0.797, lead TTC MAE 0.978 -> 0.890, real 2/2, false 0/0, G3 0.951 / 0.953.
   * Owner approved the A/B video (E:/week_runs/ab_g7/ab_g7.mp4) 2026-11-23. Rollback: "app" (still selectable with the lead extra).
   */
  const val LEAD = "geo_hold"
  ```
- Change `interactiveRunConfig()` to `RunConfig(range = RANGE, ttc = TTC, lead = LEAD)`.

## 2. proto/java/com/fa26ai71/adas/proto/ProtoActivity.kt
- Around line 339 (prefs restore, `interactiveRunConfig = runCatching { RunConfig.fromExtras(mapOf("range" to ..., "ttc" to ...)) }`):
  add a third map entry `"lead" to AppDefaults.LEAD`. No new pref key.
- Around line 745 (settings dialog save, `RunConfig.fromExtras(mapOf("range" to rangeEt.text.toString(), "ttc" to ttcEt.text.toString()))`):
  add `"lead" to interactiveRunConfig.lead` so a dialog save keeps the current lead.
- Nothing else in this file.

## 3. testProto/java/com/fa26ai71/adas/proto/AppDefaultsTest.kt
- In `interactiveStackIsS0`, change the first assertion to
  `assertEquals(RunConfig(range = "v2m", ttc = "ekf_h", lead = "geo_hold"), AppDefaults.interactiveRunConfig())`.
  Keep `assertEquals(RunConfig(), RunConfig.fromExtras(emptyMap()))` (headless lead stays "app").
- Add a test:
  ```kotlin
  /** amendment 26 (G7): interactive lead = geo_hold; headless lead default unchanged ("app") */
  @Test
  fun interactiveLeadIsGeoHold() {
      assertEquals("geo_hold", AppDefaults.LEAD)
      assertTrue(AppDefaults.LEAD in RunConfig.LEADS)
      assertEquals("geo_hold", AppDefaults.interactiveRunConfig().lead)
      assertEquals("app", RunConfig.fromExtras(emptyMap()).lead)
  }
  ```

Reply with a short list of the edits made.
