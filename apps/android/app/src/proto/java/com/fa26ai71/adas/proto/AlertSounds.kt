package com.fa26ai71.adas.proto

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import kotlin.math.PI
import kotlin.math.min
import kotlin.math.sin

/**
 * prototype_v2_alerts: synthesized alert sounds (no audio files, no network).
 *  - advisory chime: two soft notes 880 -> 1320 Hz, 120 ms each, quieter than the imminent alert, short vibration
 *    (NHTSA DOT HS 812 360: cautionary warnings less intense than imminent ones; slow, single-burst = low urgency)
 *  - imminent (addendum_b): 1 burst of ~0.7 s of 50 ms pulses with 30 ms gaps (IVBSS light-vehicle FCW alert pulse pattern, Crash Warning
 *    Interface Metrics report, rosap dot/34565), components 700 / 1100 / 1500 Hz (812 360: 500-2500 Hz, >= 2 components in 500-1500 Hz),
 *    USAGE_ALARM; started by [AlertTiers] only when level 2 is held >= 0.5 s above 15 km/h, at most once per 3 s. Vibration pattern.
 * [PcmSynth] holds the pure sample generation (unit tested).
 */
class AlertSounds(context: Context, captureFriendly: Boolean = false) {
    // captureFriendly (extra alert_stream=media, demo recordings only): USAGE_MEDIA for both sounds, because Android playback capture (the
    // screen recorder's "media sound") only records USAGE_MEDIA / GAME / UNKNOWN, not ALARM / NAVIGATION_GUIDANCE (AudioPlaybackCaptureConfiguration)
    private val usageAdvisory = if (captureFriendly) AudioAttributes.USAGE_MEDIA else AudioAttributes.USAGE_ASSISTANCE_NAVIGATION_GUIDANCE
    private val usageImminent = if (captureFriendly) AudioAttributes.USAGE_MEDIA else AudioAttributes.USAGE_ALARM
    @Volatile var enabled = true
    @Volatile var volume = 0.8f
        set(v) { field = v.coerceIn(0f, 1f) }

    private val vibrator: Vibrator? = runCatching {
        if (Build.VERSION.SDK_INT >= 31) (context.getSystemService(VibratorManager::class.java))?.defaultVibrator
        else @Suppress("DEPRECATION") context.getSystemService(Vibrator::class.java)
    }.getOrNull()

    private val chime: AudioTrack? = build(PcmSynth.chime(), usageAdvisory)
    private val imminent: AudioTrack? = build(PcmSynth.imminent(), usageImminent)
    private val rightPath: AudioTrack? = build(PcmSynth.rightPath(), usageAdvisory)

    private fun build(pcm: ShortArray, usage: Int): AudioTrack? = runCatching {
        val t = AudioTrack.Builder()
            .setAudioAttributes(AudioAttributes.Builder().setUsage(usage).setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build())
            .setAudioFormat(AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT).setSampleRate(PcmSynth.RATE)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            .setTransferMode(AudioTrack.MODE_STATIC)
            .setBufferSizeInBytes(pcm.size * 2)
            .build()
        t.write(pcm, 0, pcm.size)
        t
    }.onFailure { Log.w("AdasProto", "alert track", it) }.getOrNull()

    @Synchronized
    private fun replay(t: AudioTrack?, gain: Float) {
        t ?: return
        runCatching {
            if (t.playState == AudioTrack.PLAYSTATE_PLAYING) t.stop()
            t.reloadStaticData()
            t.setVolume(gain)
            t.play()
        }.onFailure { Log.w("AdasProto", "alert play", it) }
    }

    fun advisory() {
        if (!enabled) return
        replay(chime, volume * 0.55f)
        vibrate(longArrayOf(0, 80), intArrayOf(0, 120))
    }

    /** amendment 80: two low notes, unlike the forward chime. */
    fun rightPath() {
        if (!enabled) return
        replay(rightPath, volume * 0.7f)
        vibrate(longArrayOf(0, 60, 60, 60), intArrayOf(0, 140, 0, 140))
    }

    fun imminentStart() {
        if (!enabled) return
        replay(imminent, volume)
        vibrate(longArrayOf(0, 300, 120, 300), intArrayOf(0, 200, 0, 200))
    }

    @Synchronized
    fun imminentStop() {
        runCatching { if (imminent?.playState == AudioTrack.PLAYSTATE_PLAYING) imminent.stop() }
        runCatching { vibrator?.cancel() }
    }

    private fun vibrate(timings: LongArray, amps: IntArray) {
        runCatching { vibrator?.vibrate(VibrationEffect.createWaveform(timings, amps, -1)) }
    }

    fun release() {
        runCatching { chime?.release() }
        runCatching { imminent?.release() }
        runCatching { rightPath?.release() }
    }
}

/** Pure PCM generation for [AlertSounds] (16-bit mono). */
object PcmSynth {
    const val RATE = 44100

    private fun ms(v: Double) = (v / 1000.0 * RATE).toInt()

    /** Tone of [ms] milliseconds: sum of [freqs] (equal weights), linear on / off ramps, peak [amp] (0..1). */
    fun tone(freqs: List<Double>, durMs: Double, amp: Double, rampOnMs: Double = 5.0, rampOffMs: Double = 20.0): ShortArray {
        val n = ms(durMs)
        val on = ms(rampOnMs).coerceAtLeast(1)
        val off = ms(rampOffMs).coerceAtLeast(1)
        return ShortArray(n) { i ->
            val env = min(1.0, min(i.toDouble() / on, (n - 1 - i).toDouble() / off)).coerceAtLeast(0.0)
            val s = freqs.sumOf { sin(2 * PI * it * i / RATE) } / freqs.size
            (s * env * amp * Short.MAX_VALUE).toInt().toShort()
        }
    }

    fun silence(durMs: Double) = ShortArray(ms(durMs))

    fun chime(): ShortArray = tone(listOf(880.0), 120.0, 0.6, 5.0, 40.0) + tone(listOf(1320.0), 120.0, 0.6, 5.0, 60.0)

    /** amendment 80: two 90 ms notes at 600 Hz with a 60 ms gap. */
    fun rightPath(): ShortArray = tone(listOf(600.0), 90.0, 0.7) + silence(60.0) + tone(listOf(600.0), 90.0, 0.7)

    /** addendum_b: one burst = [PULSES] pulses of 50 ms with 30 ms gaps (~0.7 s), lower components, amplitude 0.75 (was 3 bursts, 0.9). */
    fun imminent(): ShortArray {
        val pulse = tone(IMMINENT_FREQS, 50.0, 0.75, 5.0, 20.0)
        return (0 until PULSES).fold(ShortArray(0)) { a, k -> if (k == 0) a + pulse else a + silence(30.0) + pulse }
    }

    const val PULSES = 9
    /** 500-2500 Hz with >= 2 components in 500-1500 Hz (NHTSA DOT HS 812 360) */
    val IMMINENT_FREQS = listOf(700.0, 1100.0, 1500.0)
}
