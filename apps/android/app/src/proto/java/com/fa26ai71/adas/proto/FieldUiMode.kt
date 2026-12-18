package com.fa26ai71.adas.proto

/**
 * amendment 80 addendum_80i: when the field UI (addendum_80d / 80e / 80f / 80h presentation) is shown. Presentation only; levels, ttc,
 * range and lead are the same either way.
 *  - headless runs: only the demo=1 extra decides (as before)
 *  - interactive: the live camera always; a video replay only with the setting "Field-UI cho video replay" (default off = as before)
 */
object FieldUiMode {
    fun enabled(headlessDemo: Boolean?, camera: Boolean, video: Boolean, replaySetting: Boolean): Boolean =
        headlessDemo ?: (camera || (video && replaySetting))

    /** A replay paints the decoded frame under the overlay; the live camera has its preview there. */
    fun paintsFrame(headless: Boolean, video: Boolean): Boolean = headless || video

    /** addendum_80j: the assumed A73 path of a replay stays fixed; others follow the lane (addendum_80b). */
    fun wheelPathFollowsLane(assumedReplayCal: Boolean): Boolean = !assumedReplayCal

    /** addendum_80k: a built-in scenario's field_ui (scenarios.json) decides for its replay; otherwise the setting. */
    fun replaySetting(scenario: Boolean?, setting: Boolean): Boolean = scenario ?: setting
}
