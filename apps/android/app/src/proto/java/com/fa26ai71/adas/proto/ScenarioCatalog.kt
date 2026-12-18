package com.fa26ai71.adas.proto

import android.content.Context
import org.json.JSONObject
import java.io.File

/** One built-in replay scenario: an A73 drive clip and the GPS rows of the same window (video_ms in clip time). */
data class Scenario(
    val id: String,
    val title: String,
    val description: String,
    val clip: String,
    val gps: String,
    val durationS: Double,
    val clipSha256: String,
    val gpsSha256: String,
    /** addendum_80k: field UI on/off for this scenario's replay; null = the replay setting decides. */
    val fieldUi: Boolean? = null,
) {
    /** Label of the Video source list, e.g. "01  Following a slowing truck". */
    val label: String get() = "$id  $title"
}

/**
 * Built-in replay scenarios shipped in assets/scenarios (scenarios.json written by scripts/demo/build_scenarios.py).
 * Clips are copied once to filesDir/scenarios (MediaExtractor reads a file URI like the Movies/AdasProto clips); the GPS
 * CSV is read straight from the asset and parsed by [GpsCsvSpeed].
 */
object ScenarioCatalog {
    const val DIR = "scenarios"
    const val INDEX = "$DIR/scenarios.json"

    fun parse(json: String): List<Scenario> {
        val arr = JSONObject(json).getJSONArray("scenarios")
        return (0 until arr.length()).map { i ->
            val o = arr.getJSONObject(i)
            Scenario(
                id = o.getString("id"),
                title = o.getString("title"),
                description = o.getString("description"),
                clip = o.getString("clip"),
                gps = o.getString("gps"),
                durationS = o.getDouble("duration_s"),
                clipSha256 = o.getString("clip_sha256"),
                gpsSha256 = o.getString("gps_sha256"),
                fieldUi = if (o.has("field_ui")) o.getBoolean("field_ui") else null,
            )
        }
    }

    /** Empty list when the APK has no scenarios (asset missing or unreadable). */
    fun load(context: Context): List<Scenario> = try {
        context.assets.open(INDEX).bufferedReader().use { parse(it.readText()) }
    } catch (_: Exception) {
        emptyList()
    }

    /** The clip as a local file; copied from the APK on first use, re-copied when the size differs (new APK). */
    fun clipFile(context: Context, s: Scenario): File {
        val out = File(File(context.filesDir, DIR).apply { mkdirs() }, s.clip)
        val expected = context.assets.openFd("$DIR/${s.clip}").use { it.length }
        if (!out.isFile || out.length() != expected) {
            val tmp = File(out.path + ".part")
            context.assets.open("$DIR/${s.clip}").use { inp -> tmp.outputStream().use { inp.copyTo(it, 1 shl 20) } }
            if (!tmp.renameTo(out)) {
                out.delete()
                tmp.renameTo(out)
            }
        }
        return out
    }

    fun gpsText(context: Context, s: Scenario): String =
        context.assets.open("$DIR/${s.gps}").bufferedReader().use { it.readText() }
}
