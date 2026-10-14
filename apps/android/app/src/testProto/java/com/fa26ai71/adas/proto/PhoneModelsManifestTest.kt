package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.charset.StandardCharsets

class PhoneModelsManifestTest {
    @Test
    fun selectsInt8ByDefaultAndFp32WhenRequested() {
        val text = load("models/phone_models_manifest.json")
        val int8 = PhoneModelsManifest.selectDetector(text, imgsz = 320, precision = "int8")
        assertEquals("int8", int8.precisionLabel)
        assertTrue(int8.file.contains("int8"))
        assertEquals(64, int8.sha256.length)
        assertEquals("models/" + int8.file, int8.assetPath)

        val fp32 = PhoneModelsManifest.selectDetector(text, imgsz = 320, precision = "fp32")
        assertEquals("fp32", fp32.precisionLabel)
        assertTrue(!fp32.file.contains("int8"))
        assertEquals(64, fp32.sha256.length)
        assertTrue(int8.sha256 != fp32.sha256)
    }

    @Test
    fun selectsFromInlineManifest() {
        val json = """
        {
          "models": [
            {"file":"y_fp32.onnx","imgsz":320,"sha256":"%s"},
            {"file":"y_int8.onnx","imgsz":320,"precision":"int8 (Conv-only)","sha256":"%s"},
            {"file":"y_416.onnx","imgsz":416,"sha256":"%s"}
          ]
        }
        """.trimIndent().format("a".repeat(64), "b".repeat(64), "c".repeat(64))
        val i8 = PhoneModelsManifest.selectDetector(json, precision = "int8")
        assertEquals("y_int8.onnx", i8.file)
        val f = PhoneModelsManifest.selectDetector(json, precision = "fp32")
        assertEquals("y_fp32.onnx", f.file)
    }

    private fun load(path: String): String {
        val stream = javaClass.classLoader!!.getResourceAsStream(path)
            ?: error("missing classpath resource $path")
        return stream.bufferedReader(StandardCharsets.UTF_8).readText()
    }
}
