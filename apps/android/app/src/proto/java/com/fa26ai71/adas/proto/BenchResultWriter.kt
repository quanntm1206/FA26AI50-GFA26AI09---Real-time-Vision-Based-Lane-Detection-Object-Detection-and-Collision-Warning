package com.fa26ai71.adas.proto

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

object BenchResultWriter {
    val HEADER_KEYS = listOf(
        "device_model",
        "android_sdk",
        "app_version",
        "models",
        "ort_version",
        "intra_op_threads",
        "start_time_ms",
        "end_time_ms",
        "item_count",
        "ok_count",
        "error_count",
    )

    val ITEM_KEYS = listOf(
        "id",
        "file",
        "tasks",
        "timestamp_ms",
        "thermal_status",
        "battery_temp_c",
        "paused_s",
    )

    fun buildDocument(
        set: String,
        header: JSONObject,
        items: JSONArray,
    ): JSONObject {
        for (key in HEADER_KEYS) {
            require(header.has(key)) { "header missing key: $key" }
        }
        return JSONObject()
            .put("set", set)
            .put("header", header)
            .put("items", items)
    }

    fun writeAtomic(target: File, content: String) {
        val parent = target.parentFile ?: error("no parent for $target")
        parent.mkdirs()
        val tmp = File(parent, "${target.name}.tmp")
        tmp.writeText(content)
        if (target.exists() && !target.delete()) {
            // Fall through to copy overwrite.
        }
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        require(target.isFile) { "atomic write failed for ${target.absolutePath}" }
    }

    fun writeResults(outDir: File, document: JSONObject) {
        writeAtomic(File(outDir, "results.json"), document.toString(2))
    }

    fun writeProgress(outDir: File, done: Int, total: Int) {
        outDir.mkdirs()
        File(outDir, "progress.txt").writeText("done $done/$total\n")
    }

    fun writeDoneMarker(outDir: File) {
        outDir.mkdirs()
        File(outDir, "DONE").writeText("ok\n")
    }

    fun modelEntry(name: String, asset: String, sha256: String): JSONObject =
        JSONObject()
            .put("name", name)
            .put("asset", asset)
            .put("sha256", sha256)
}
