package com.fa26ai71.adas.proto

import org.json.JSONObject

/**
 * Selects a YOLO detector entry from phone_models_manifest.json by imgsz + precision.
 * Precision values: "int8" (default) or "fp32".
 */
object PhoneModelsManifest {
    data class DetectorEntry(
        val file: String,
        val assetPath: String,
        val sha256: String,
        val imgsz: Int,
        val precisionLabel: String,
    )

    fun selectDetector(
        manifestJson: String,
        imgsz: Int = 320,
        precision: String = "int8",
    ): DetectorEntry {
        val wantInt8 = precision.equals("int8", ignoreCase = true)
        val models = JSONObject(manifestJson).getJSONArray("models")
        var fallback: DetectorEntry? = null
        for (i in 0 until models.length()) {
            val m = models.getJSONObject(i)
            if (m.getInt("imgsz") != imgsz) continue
            val file = m.getString("file")
            val sha = m.getString("sha256")
            val precField = m.optString("precision", "")
            val isInt8 = precField.contains("int8", ignoreCase = true) ||
                file.contains("int8", ignoreCase = true)
            val entry = DetectorEntry(
                file = file,
                assetPath = "models/$file",
                sha256 = sha,
                imgsz = imgsz,
                precisionLabel = if (isInt8) "int8" else "fp32",
            )
            if (wantInt8 && isInt8) return entry
            if (!wantInt8 && !isInt8) return entry
            if (fallback == null) fallback = entry
        }
        return fallback
            ?: error("phone_models_manifest has no imgsz=$imgsz model for precision=$precision")
    }
}
