plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// app_fps_protocol_v1 amendment 1 spike 7: lane student (QDQ) on the Hexagon HTP through onnxruntime's QNN execution provider.
// Separate package; not a product.
android {
    namespace = "com.fa26ai71.qnnspike"
    compileSdk = 35
    defaultConfig {
        applicationId = "com.fa26ai71.qnnspike"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    // QNN skel / stub libraries must stay as files on disk for FastRPC
    packaging { jniLibs { useLegacyPackaging = true } }
}

dependencies {
    // Maven Central maven-metadata.xml checked 2026-11-12: latest 1.29.0
    implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0")
}
