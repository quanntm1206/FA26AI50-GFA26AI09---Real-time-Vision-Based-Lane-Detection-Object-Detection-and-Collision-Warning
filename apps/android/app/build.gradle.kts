plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.serialization")
}

android {
    namespace = "com.fa26ai71.adas"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.fa26ai71.laneteach"
        minSdk = 29
        targetSdk = 35
        versionCode = 18
        versionName = "0.5.10"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk {
            abiFilters += "arm64-v8a"   // Samsung Galaxy A73 (Snapdragon 778G, arm64)
        }
    }

    flavorDimensions += "app"
    productFlavors {
        create("teach") {
            dimension = "app"
            buildConfigField("boolean", "MARKING", "false")
            buildConfigField("String", "APP_DIR", "\"LaneTeach\"")
            buildConfigField("String", "DETECTOR", "\"ufld\"")
            manifestPlaceholders["appLabel"] = "LaneTeach"
        }
        create("marking") {
            dimension = "app"
            applicationId = "com.fa26ai71.lanemarking"
            versionNameSuffix = "-marking"
            buildConfigField("boolean", "MARKING", "true")
            buildConfigField("String", "APP_DIR", "\"LaneMarking\"")
            buildConfigField("String", "DETECTOR", "\"ufld\"")
            manifestPlaceholders["appLabel"] = "LaneMarking"
        }
        create("marking2") {
            dimension = "app"
            applicationId = "com.fa26ai71.lanemarking2"
            versionNameSuffix = "-marking2"
            buildConfigField("boolean", "MARKING", "true")
            buildConfigField("String", "APP_DIR", "\"LaneMarking2\"")
            buildConfigField("String", "DETECTOR", "\"clrnet\"")
            manifestPlaceholders["appLabel"] = "LaneMarking 2"
        }
        create("proto") {
            dimension = "app"
            applicationId = "com.fa26ai71.adasproto"
            versionNameSuffix = "-proto"
            buildConfigField("boolean", "MARKING", "false")
            buildConfigField("String", "APP_DIR", "\"AdasProto\"")
            buildConfigField("String", "DETECTOR", "\"ufld\"")
            manifestPlaceholders["appLabel"] = "ADAS Proto v1"
        }
        // app_test_protocol_v1: same sources as proto (see sourceSets), own package + log dir so it installs next to AdasProto
        create("adastest") {
            dimension = "app"
            applicationId = "com.fa26ai71.adastest"
            versionNameSuffix = "-adastest"
            buildConfigField("boolean", "MARKING", "false")
            buildConfigField("String", "APP_DIR", "\"AdasTest\"")
            buildConfigField("String", "DETECTOR", "\"ufld\"")
            manifestPlaceholders["appLabel"] = "ADAS Thesis"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        buildConfig = true
    }
    androidResources {
        noCompress += "onnx"
        noCompress += "mp4"   // assets/scenarios clips: ScenarioCatalog.clipFile uses openFd (stored entries only)
    }
    // QNN HTP skel / stub libraries must be real files in nativeLibraryDir for FastRPC (adastest QnnLaneRuntime)
    packaging { jniLibs { useLegacyPackaging = true } }
    testOptions {
        unitTests.isIncludeAndroidResources = true
    }

    sourceSets {
        getByName("proto") {
            // CLRNet-R18 from marking2 assets (models/clrnet-r18.onnx only via that tree).
            // File lives at src/marking2/assets/models/clrnet-r18.onnx (gitignored *.onnx).
            assets.srcDir("src/marking2/assets")
        }
        getByName("testProto") {
            resources.srcDir("src/proto/assets")
            resources.srcDir("src/main/assets")
            resources.srcDir("src/test/resources")
        }
        getByName("adastest") {
            java.srcDir("src/proto/java")
            res.srcDir("src/proto/res")
            assets.srcDir("src/proto/assets")
            assets.srcDir("src/marking2/assets")
            manifest.srcFile("src/proto/AndroidManifest.xml")
        }
        getByName("testAdastest") {
            java.srcDir("src/testProto/java")
            resources.srcDir("src/testProto/resources")
            resources.srcDir("src/proto/assets")
            resources.srcDir("src/main/assets")
            resources.srcDir("src/test/resources")
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.activity:activity-ktx:1.10.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.camera:camera-core:1.4.1")
    implementation("androidx.camera:camera-camera2:1.4.1")
    implementation("androidx.camera:camera-lifecycle:1.4.1")
    implementation("androidx.camera:camera-view:1.4.1")
    implementation("androidx.camera:camera-video:1.4.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
    // adastest: onnxruntime-android-qnn (same Java API + the QNN EP, Hexagon HTP lane; app_fps_protocol_v1 amendment 1c; Maven Central
    // maven-metadata.xml checked 2026-11-12: latest 1.29.0). The other flavors keep onnxruntime-android 1.20.0.
    for (f in listOf("teach", "marking", "marking2", "proto")) add("${f}Implementation", "com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    "adastestImplementation"("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0")
    // E5 phone bench: LiteRT classic Interpreter (CPU/XNNPACK + GpuDelegate). 1.4.2 is the last 1.x (2026-03-16); 2.x ships
    // Kotlin 2.4 metadata that this project's Kotlin 2.0.21 cannot read
    "protoImplementation"("com.google.ai.edge.litert:litert:1.4.2")
    "protoImplementation"("com.google.ai.edge.litert:litert-gpu:1.4.2")
    "protoImplementation"("com.google.ai.edge.litert:litert-gpu-api:1.4.2")
    "adastestImplementation"("com.google.ai.edge.litert:litert:1.4.2")
    "adastestImplementation"("com.google.ai.edge.litert:litert-gpu:1.4.2")
    "adastestImplementation"("com.google.ai.edge.litert:litert-gpu-api:1.4.2")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}
