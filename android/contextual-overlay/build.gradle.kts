import java.security.MessageDigest
import java.util.Properties
import javax.inject.Inject
import org.gradle.api.DefaultTask
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.RegularFileProperty
import org.gradle.api.provider.Property
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputFile
import org.gradle.api.tasks.Internal
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import org.gradle.process.ExecOperations

plugins {
    id("com.android.library")
}
// Explicit model-free CI profile; the normal build keeps all native components.
val protocolChecksOnly = providers.gradleProperty("rootsProtocolChecksOnly").orElse("false").get().toBoolean()
val rootsTreeEnabled = providers.gradleProperty("rootsEnableTree").orElse("true")
val rootsSqliteDir = providers.gradleProperty("rootsSqliteAmalgamationDir")
    .orElse(providers.environmentVariable("ROOTS_SQLITE_DIR"))
val rootsKleidiAI = providers.gradleProperty("rootsEnableKleidiAI").orElse("true")
val rootsVulkan = providers.gradleProperty("rootsEnableVulkan").orElse("false")
// RAX uses its own Vulkan 1.0 loader and dynamically resolves 1.1 features.
// Keep this independent of the optional legacy GGML-Vulkan brain.
val rootsRaxVulkan = providers.gradleProperty("rootsEnableRaxVulkan").orElse("true")
val rootsVulkanSdk = providers.gradleProperty("rootsVulkanSdk")
val rootsSpirvHeaders = providers.gradleProperty("rootsSpirvHeadersDir")
val rootsVulkanHostToolchain = providers.gradleProperty("rootsVulkanHostToolchain")
// Default to the independently compiled brain when present. Fail closed on
// stale/incomplete artifacts rather than silently reusing incompatible JNI.
val brainCache = rootProject.file(".roots-brain")
val brainManifest = brainCache.resolve("brain.properties")
val brainJniDir = brainCache.resolve("jniLibs")
val brainLib = brainJniDir.resolve("arm64-v8a/libroots_plamo.so")
val brainMode = providers.gradleProperty("rootsUsePrebuiltBrain").orElse("auto").get().lowercase()
require(brainMode in setOf("auto", "true", "false")) { "rootsUsePrebuiltBrain must be auto, true or false" }
val usePrebuiltBrain = !protocolChecksOnly && (brainMode == "true" || (brainMode == "auto" && (brainManifest.exists() || brainLib.exists())))
fun sha256(bytes: ByteArray): String = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it.toInt() and 255) }
var nativeMinSdk = if (rootsVulkan.get().toBoolean()) 28 else 26
if (usePrebuiltBrain) {
    val invalid = "Native brain cache is missing/stale. Run build-brain.cmd or use -ProotsUsePrebuiltBrain=false."
    require(brainManifest.isFile && brainLib.isFile) { invalid }
    val manifest = Properties().apply { brainManifest.inputStream().use { load(it) } }
    val source = file("src/main/cpp")
    val provider = file("src/main/java/com/wds/sixstars/contextoverlay/LocalPLaMoTranslationProvider.java")
    val signatures = provider.readLines().map { it.trim() }.filter { it.startsWith("static native ") }.joinToString("\n")
    require(manifest.getProperty("format") == "1" && manifest.getProperty("abi") == "arm64-v8a" &&
        manifest.getProperty("cmake_sha256") == sha256(source.resolve("CMakeLists.txt").readBytes()) &&
        manifest.getProperty("cpp_sha256") == sha256(source.resolve("roots_plamo.cpp").readBytes()) &&
        manifest.getProperty("jni_sha256") == sha256(signatures.toByteArray(Charsets.UTF_8)) &&
        manifest.getProperty("library_sha256") == sha256(brainLib.readBytes())) { invalid }
    require(manifest.getProperty("ndk_version") == (rootProject.extra["rootsNdkVersion"] as String)) {
        "Cached brain NDK differs from selected NDK (or its version is unknown). Run build-brain.cmd again."
    }
    val expectedApi = if (manifest.getProperty("vulkan") == "ON") 28 else 26
    require(manifest.getProperty("android_api")?.toIntOrNull() == expectedApi) { invalid }
    nativeMinSdk = expectedApi
    listOf("rootsEnableKleidiAI" to "kleidiai", "rootsEnableVulkan" to "vulkan").forEach { (property, key) ->
        providers.gradleProperty(property).orNull?.let { value ->
            require(manifest.getProperty(key) == if (value.toBoolean()) "ON" else "OFF") {
                "Cached brain profile differs from $property. Rebuild with build-brain.cmd or use -ProotsUsePrebuiltBrain=false."
            }
        }
    }
    logger.lifecycle("Roots: reusing cached ARM64 brain (${manifest.getProperty("kleidiai")} KleidiAI, ${manifest.getProperty("vulkan")} Vulkan)")
}
// Generate actual linguistic data at build time, not during app execution.
// AGP 9.2 rejects providers in legacy SourceSets. Expose the generated
// asset root as a typed task output for the variant Sources API instead.
abstract class PrepareExpressionResourcesTask : DefaultTask() {
    @get:InputFile
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val converter: RegularFileProperty

    @get:Input
    abstract val pythonExecutable: Property<String>

    // Shared verified download cache is only an implementation detail, not
    // an asset or an input that changes the generated pack's contents.
    @get:Internal
    abstract val sourceCache: DirectoryProperty

    @get:OutputDirectory
    abstract val outputDirectory: DirectoryProperty

    @get:Inject
    abstract val execOperations: ExecOperations

    @TaskAction
    fun generate() {
        execOperations.exec {
            commandLine(
                pythonExecutable.get(),
                converter.get().asFile.absolutePath,
                "--output", outputDirectory.dir("expression").get().asFile.absolutePath,
                "--cache", sourceCache.get().asFile.absolutePath
            )
        }
    }
}

val prepareExpressionResources = tasks.register<PrepareExpressionResourcesTask>("prepareExpressionResources") {
    converter.set(rootProject.file("../scripts/Prepare-ExpressionResources.py"))
    sourceCache.set(rootProject.file("../build/expression-resources-cache"))
    // Set explicitly so every variant consumes the same immutable resource
    // pack rather than letting AGP assign different per-variant conventions.
    outputDirectory.set(layout.buildDirectory.dir("generated/expression-assets"))
    pythonExecutable.set(providers.environmentVariable("ROOTS_PYTHON").orElse(
        if (System.getProperty("os.name").startsWith("Windows", ignoreCase = true)) "python" else "python3"))
}
logger.lifecycle("Roots: native Tree ${if (rootsTreeEnabled.get().toBoolean()) "enabled" else "disabled"}")
android {
    namespace = "com.wds.sixstars.contextoverlay"
    compileSdk = 36
    if (!protocolChecksOnly) ndkVersion = rootProject.extra["rootsNdkVersion"] as String
    defaultConfig {
        minSdk = nativeMinSdk
        if (!protocolChecksOnly) ndk { abiFilters += listOf("arm64-v8a") }
        if (!protocolChecksOnly) externalNativeBuild {
            cmake {
                arguments += "-DROOTS_ENABLE_KLEIDIAI=${if (rootsKleidiAI.get().toBoolean()) "ON" else "OFF"}"
                arguments += "-DROOTS_ENABLE_VULKAN=${if (rootsVulkan.get().toBoolean()) "ON" else "OFF"}"
                arguments += "-DROOTS_APP_RAX_VULKAN=${if (rootsRaxVulkan.get().toBoolean()) "ON" else "OFF"}"
                rootsVulkanSdk.orNull?.let { arguments += "-DROOTS_VULKAN_SDK=${file(it).absolutePath}" }
                rootsSpirvHeaders.orNull?.let { arguments += "-DROOTS_SPIRV_HEADERS_DIR=${file(it).absolutePath}" }
                rootsVulkanHostToolchain.orNull?.let { arguments += "-DGGML_VULKAN_SHADERS_GEN_TOOLCHAIN=${file(it).absolutePath}" }
                arguments += "-DROOTS_ENABLE_TREE=${if (rootsTreeEnabled.get().toBoolean()) "ON" else "OFF"}"
                arguments += "-DROOTS_TREE_TESTS=OFF"
                arguments += "-DROOTS_USE_PREBUILT_BRAIN=${if (usePrebuiltBrain) "ON" else "OFF"}"
                rootsSqliteDir.orNull?.let { arguments += "-DROOTS_SQLITE_AMALGAMATION_DIR=${file(it).absolutePath}" }
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // Optional independently built Rust transport; does not invalidate the brain cache.
    sourceSets { named("main").configure { jniLibs.srcDir(rootProject.file(".roots-whirlwind/jniLibs")) } }
    if (!protocolChecksOnly && usePrebuiltBrain) {
        // AGP 9.2+ getter exposes a legacy source-set type (Google issue 550220873).
        sourceSets {
            named("main").configure {
                jniLibs.srcDir(brainJniDir)
            }
        }
    }
    if (!protocolChecksOnly) {
        externalNativeBuild { cmake { path = file("../../native/android-runtime/CMakeLists.txt"); version = "3.22.1" } }
    }
    lint {
        abortOnError = true
    }
}

// The variant API carries the producer task dependency into asset merging.
// Leave the model-free protocol profile free of generated Android assets.
androidComponents {
    if (!protocolChecksOnly) {
        onVariants(selector().all()) { variant ->
            variant.sources.assets?.addGeneratedSourceDirectory(
                prepareExpressionResources,
                PrepareExpressionResourcesTask::outputDirectory
            )
        }
    }
}

dependencies {
    implementation("com.squareup.okhttp3:okhttp:5.4.0")
    implementation("com.samskivert:jmustache:1.16")
    // Small bundled language classifier; no Roots brain/llama.cpp rebuild.
    implementation("com.google.mlkit:language-id:17.0.6")
    testImplementation("junit:junit:4.13.2")
}
