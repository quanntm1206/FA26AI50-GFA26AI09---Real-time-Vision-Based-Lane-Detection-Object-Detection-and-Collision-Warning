plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// app_fps_protocol_v1 amendment 1 spike: LiteRT 2.x CompiledModel (GPU accelerator) vs the app's LiteRT 1.4.2 GpuDelegate.
// Separate package so the main app keeps LiteRT 1.4.2 (litert 2.x Interpreter is CPU-only). Not a product.
android {
    namespace = "com.fa26ai71.litert2spike"
    compileSdk = 35
    defaultConfig {
        applicationId = "com.fa26ai71.litert2spike"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
        // litert 2.3.2 ships Kotlin 2.4 metadata; the project compiler is 2.0.21 (spike only, the app is not affected)
        freeCompilerArgs += listOf("-Xskip-metadata-version-check")
    }
    packaging { jniLibs { useLegacyPackaging = true } }
}

dependencies {
    // versions checked on Google Maven 2026-11-12: litert / litert-gpu latest 2.3.2
    implementation("com.google.ai.edge.litert:litert:2.3.2")
    implementation("com.google.ai.edge.litert:litert-gpu:2.3.2")
}
