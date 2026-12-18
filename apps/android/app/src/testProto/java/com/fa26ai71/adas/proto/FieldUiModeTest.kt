package com.fa26ai71.adas.proto

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** addendum_80i: when the field UI is shown, and who paints the frame under it. */
class FieldUiModeTest {
    @Test fun liveCameraAlwaysField() {
        assertTrue(FieldUiMode.enabled(headlessDemo = null, camera = true, video = false, replaySetting = false))
    }

    @Test fun interactiveReplayDefaultOffIsUnchanged() {
        assertFalse(FieldUiMode.enabled(headlessDemo = null, camera = false, video = true, replaySetting = false))
    }

    @Test fun interactiveReplayWithSettingIsField() {
        assertTrue(FieldUiMode.enabled(headlessDemo = null, camera = false, video = true, replaySetting = true))
    }

    @Test fun settingDoesNotTouchStreamsOrHome() {
        assertFalse(FieldUiMode.enabled(headlessDemo = null, camera = false, video = false, replaySetting = true))
    }

    @Test fun headlessRunsFollowTheDemoExtraOnly() {
        assertTrue(FieldUiMode.enabled(headlessDemo = true, camera = false, video = true, replaySetting = false))
        assertFalse(FieldUiMode.enabled(headlessDemo = false, camera = false, video = true, replaySetting = true))
    }

    @Test fun replaysPaintTheFrameTheLiveCameraDoesNot() {
        assertTrue(FieldUiMode.paintsFrame(headless = true, video = true))
        assertTrue(FieldUiMode.paintsFrame(headless = false, video = true))
        assertFalse(FieldUiMode.paintsFrame(headless = false, video = false))
    }

    @Test fun assumedReplayWheelPathIsFixed() {
        assertFalse(FieldUiMode.wheelPathFollowsLane(assumedReplayCal = true))
        assertTrue(FieldUiMode.wheelPathFollowsLane(assumedReplayCal = false))
    }

    @Test fun everyScenarioUsesTheFieldPresentation() {   // addendum_80l (presentation); 80k table decides the rules
        assertTrue(FieldUiMode.replaySetting(scenario = true, setting = false))
        assertTrue(FieldUiMode.replaySetting(scenario = false, setting = false))
        assertTrue(FieldUiMode.replaySetting(scenario = null, setting = true))
        assertFalse(FieldUiMode.replaySetting(scenario = null, setting = false))
    }

    @Test fun fieldRulesFollowTheScenarioTable() {   // addendum_80k / 80l
        assertTrue(FieldUiMode.rules(scenario = true))
        assertFalse(FieldUiMode.rules(scenario = false))
        assertTrue(FieldUiMode.rules(scenario = null))   // Gallery clips, camera: the presentation and its rules go together
    }
}
