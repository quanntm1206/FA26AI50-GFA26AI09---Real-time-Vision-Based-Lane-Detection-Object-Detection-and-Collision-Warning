plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "vn.fa26.adaspipe"
    compileSdk = 35
    defaultConfig {
        applicationId = "vn.fa26.adaspipe"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += "arm64-v8a" }   // Galaxy A73 (Snapdragon 778G)
    }
    buildTypes { getByName("release") { isMinifyEnabled = false; signingConfig = signingConfigs.getByName("debug") } }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
}

kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }

dependencies {
    // same ONNX Runtime version as the team's LaneTeach app and android_bench
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    // E4 GPU trial for the detector: LiteRT classic Interpreter + GPU delegate (Google Maven group-index, 2026-10-29)
    implementation("com.google.ai.edge.litert:litert:1.4.2")
    implementation("com.google.ai.edge.litert:litert-gpu:1.4.2")
    implementation("com.google.ai.edge.litert:litert-gpu-api:1.4.2")
}
