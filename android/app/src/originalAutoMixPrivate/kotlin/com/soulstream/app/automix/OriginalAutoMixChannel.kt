package com.soulstream.app.automix

import android.app.ActivityManager
import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.io.FileInputStream
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

/**
 * Explicit, local-only original-engine worker. Never obtains music or models
 * from the network. Model artifacts remain in app-private storage.
 * Only an explicitly isolated private test APK can bundle the four verified
 * generated assets. First use copies them into private storage off the UI thread.
 */
class OriginalAutoMixChannel(private val context: Context, messenger: BinaryMessenger) {
    private val channel = MethodChannel(messenger, "com.soulstream.app/original_automix")
    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private val generation = AtomicLong()
    private val cache = File(context.cacheDir, "original-automix")
    private val models = File(context.filesDir, "original-automix-models")
    private val modelCue = File(models, "cue-detr-fp32.onnx")
    private val modelDemucs = File(models, "htdemucs-tensor-fp32.onnx")
    private val tables = File(models, "cue-preprocess-tables.bin")
    private val rhythm = File(models, "rhythm-mel-44100.bin")
    private data class Artifact(val size: Long, val sha: String)
    private data class Bundle(val files: Map<String, Artifact>)
    @Volatile private var installed: Bundle? = null
    private val sourceCueSha = "195b80f5c94e4b424b417a7c04e0aac238082c584ddcb65d01be8a97c69cadd3"
    private val sourceDemucsSha = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"
    private val assetRoot = "original-automix-models"
    private val filenames = listOf("cue-detr-fp32.onnx", "htdemucs-tensor-fp32.onnx",
        "cue-preprocess-tables.bin", "rhythm-mel-44100.bin")

    init {
        worker.execute { cache.listFiles()?.filter { it.isDirectory && it.name.matches(Regex("[a-f0-9]{32}")) && System.currentTimeMillis() - it.lastModified() > 86_400_000L }?.forEach { it.deleteRecursively() } }
        channel.setMethodCallHandler { call, result ->
            when (call.method) {
                "status" -> {
                    val request = generation.get()
                    worker.execute {
                        val ready = runCatching {
                            installBundledModels { generation.get() != request }
                            present()
                        }.getOrDefault(false)
                        main.post { result.success(mapOf(
                            "present" to (ready && generation.get() == request),
                            "revision" to "b2d4df969e4d999905145cb17bc48b137b666b8b",
                            "deviceValidated" to false
                        )) }
                    }
                }
                "cancel" -> { generation.incrementAndGet(); result.success(null) }
                "discard" -> {
                    val token = call.argument<String>("token")
                    if (token != null && token.matches(Regex("[a-f0-9]{32}"))) {
                        worker.execute { File(cache, token).deleteRecursively() }
                    }
                    result.success(null)
                }
                "prepare" -> {
                    val first = call.argument<String>("outgoing")
                    val second = call.argument<String>("incoming")
                    if (first == null || second == null || !local(first) || !local(second)) {
                        result.error("LOCAL_ONLY", "Original AutoMix needs authorized local sources", null)
                    } else if (!present()) {
                        result.error("MODEL_MISSING", "Original trained models are not installed", null)
                    } else {
                        val request = generation.incrementAndGet()
                        val performance = call.argument<String>("performance") ?: "balanced"
                        worker.execute { prepare(first, second, performance, request, result) }
                    }
                }
                else -> result.notImplemented()
            }
        }
    }
    private fun local(value: String): Boolean =
        value.startsWith("/") || Uri.parse(value).scheme == "content"
    private fun supported(): Boolean = android.os.Build.VERSION.SDK_INT >= 23 &&
        android.os.Build.SUPPORTED_ABIS.contains("arm64-v8a")
    private fun present(): Boolean = supported() && installed?.files?.all { (name, value) ->
        File(models, name).length() == value.size
    } == true

    private fun readBundle(): Bundle {
        val bytes = context.assets.open("$assetRoot/manifest.json").use { it.readBytes() }
        require(bytes.size < 65536)
        val json = JSONObject(String(bytes, Charsets.UTF_8))
        require(json.getInt("schema") == 1 &&
            json.getString("upstream") == "b2d4df969e4d999905145cb17bc48b137b666b8b" &&
            json.getString("cue_revision") == "caca89ab48f3187a98beb0fdf782e7f0626dcad2" &&
            json.getString("processor_revision") == "1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b" &&
            json.getString("cue_checkpoint_sha256") == sourceCueSha &&
            json.getString("demucs_checkpoint_sha256") == sourceDemucsSha)
        val parity = json.getJSONObject("parity")
        require(parity.getJSONObject("cue").getBoolean("preprocess_original_bytes_exact") &&
            parity.getJSONObject("cue").getDouble("max_logit_abs_error") <= .0002 &&
            parity.getJSONObject("cue").getDouble("max_box_abs_error") <= .00002 &&
            parity.getJSONObject("demucs").getDouble("split_reconstruction_error") <= .0000001 &&
            parity.getJSONObject("demucs").getDouble("onnx_reconstruction_max_abs_error") <= .0003)
        val files = json.getJSONObject("files")
        require(files.length() == filenames.size)
        val artifacts = filenames.associateWith { name ->
            val value = files.getJSONObject(name)
            Artifact(value.getLong("size"), value.getString("sha256")).also {
                require(it.sha.matches(Regex("[a-f0-9]{64}")) && it.size > 0)
            }
        }
        require(artifacts.getValue(filenames[0]) == Artifact(167034866L,
            "3effd239a23c026ee82f63305d8c43ae72bbbaeb22654d408fa3976e39c083cc"))
        require(artifacts.getValue(filenames[1]) == Artifact(174270847L,
            "0b4d5bd85e9abe3f2d80236b4d81eecb5e4fff936edd37bc86546eb6599f187d"))
        require(artifacts.getValue(filenames[2]) == Artifact(533792L,
            "337fe0a4f491c0c215c9895ab69a85ddee96904f35acfc6462c29f69f8436de4"))
        require(artifacts.getValue(filenames[3]) == Artifact(524800L,
            "ac731832a9c3585e15c48b96defd3923a4f98f90f61d298460d62923302c3f16"))
        return Bundle(artifacts)
    }

    private fun fileHash(file: File, canceled: () -> Boolean): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { stream ->
            val buffer = ByteArray(1024 * 1024)
            while (true) {
                if (canceled()) throw java.util.concurrent.CancellationException()
                val n = stream.read(buffer)
                if (n < 0) break
                digest.update(buffer, 0, n)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
    }

    private fun installBundledModels(canceled: () -> Boolean) {
        if (!supported()) return
        if (present()) return
        val bundle = readBundle()
        models.mkdirs()
        for ((name, artifact) in bundle.files) {
            if (canceled()) throw java.util.concurrent.CancellationException()
            val target = File(models, name)
            if (target.length() == artifact.size &&
                fileHash(target, canceled) == artifact.sha) continue
            require(models.usableSpace > artifact.size + 80_000_000L)
            val partial = File(models, "$name.partial")
            partial.delete()
            try {
                val digest = MessageDigest.getInstance("SHA-256")
                var total = 0L
                context.assets.open("$assetRoot/$name").use { src ->
                    partial.outputStream().use { dst ->
                        val buffer = ByteArray(1024 * 1024)
                        while (true) {
                            if (canceled()) throw java.util.concurrent.CancellationException()
                            val n = src.read(buffer)
                            if (n < 0) break
                            total += n
                            require(total <= artifact.size)
                            digest.update(buffer, 0, n)
                            dst.write(buffer, 0, n)
                        }
                    }
                }
                val actual = digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
                require(total == artifact.size && actual == artifact.sha)
                if (target.exists()) target.delete()
                require(partial.renameTo(target))
            } finally { partial.delete() }
        }
        installed = bundle
    }

    private fun sha(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it.toInt() and 255) }

    private fun copyLocal(value: String, target: File, cancel: DemucsWindowSeparator.CancellationCheck) {
        val input = if (value.startsWith("/")) FileInputStream(File(value))
            else context.contentResolver.openInputStream(Uri.parse(value))
                ?: throw IllegalStateException("Local media access is unavailable")
        input.use { src ->
            target.outputStream().use { dst ->
                val bytes = ByteArray(65536)
                var total = 0L
                while (true) {
                    if (cancel.canceled()) throw java.util.concurrent.CancellationException()
                    val n = src.read(bytes)
                    if (n < 0) break
                    total += n
                    if (total > 400L * 1024 * 1024) throw IllegalStateException("Local media exceeds budget")
                    dst.write(bytes, 0, n)
                }
            }
        }
    }
    private fun prepare(first: String, second: String, performance: String, request: Long, result: MethodChannel.Result) {
        val token = java.util.UUID.randomUUID().toString().replace("-", "")
        val directory = File(cache, token)
        val cancel = DemucsWindowSeparator.CancellationCheck { generation.get() != request }
        var retain = false
        try {
            val bundle = installed ?: throw IllegalStateException("Private model bundle unavailable")
            val cueSha = bundle.files.getValue(filenames[0]).sha
            val demucsSha = bundle.files.getValue(filenames[1]).sha
            val tablesSha = bundle.files.getValue(filenames[2]).sha
            val rhythmSha = bundle.files.getValue(filenames[3]).sha
            val memory = ActivityManager.MemoryInfo()
            val manager = context.getSystemService(ActivityManager::class.java) ?: throw IllegalStateException("Memory budget unavailable")
            manager.getMemoryInfo(memory)
            if (memory.lowMemory || memory.availMem < 2_200_000_000L)
                throw IllegalStateException("Insufficient memory for original models")
            cache.mkdirs()
            if (cache.usableSpace < 1_000_000_000L) throw IllegalStateException("Insufficient private cache space")
            directory.mkdirs()
            val a = File(directory, "input-a"); val b = File(directory, "input-b")
            copyLocal(first, a, cancel); copyLocal(second, b, cancel)
            val files = listOf("a.stereo", "a.mono", "b.stereo", "b.mono").map { File(directory, it) }
            val outgoing = OriginalMediaDecode.decode(a, files[0], files[1])
            if (cancel.canceled()) throw java.util.concurrent.CancellationException()
            val incoming = OriginalMediaDecode.decode(b, files[2], files[3])
            a.delete(); b.delete()
            manager.getMemoryInfo(memory)
            val estimated = 1_300_000_000L + 64L * (outgoing.frames.toLong() + incoming.frames.toLong())
            if (memory.lowMemory || memory.availMem < estimated) throw IllegalStateException("Insufficient memory for source and original stem timeline")
            if (cancel.canceled()) throw java.util.concurrent.CancellationException()
            val tableBytes = tables.readBytes(); val rhythmBytes = rhythm.readBytes()
            if (sha(tableBytes) != tablesSha || sha(rhythmBytes) != rhythmSha)
                throw IllegalStateException("Original mel table checksum failed")
            val reader = ByteBuffer.wrap(tableBytes).order(ByteOrder.LITTLE_ENDIAN)
            reader.position(8)
            val m22 = DemucsWindowSeparator.direct(128 * 1025)
            val hann = DemucsWindowSeparator.direct(2048)
            val m44 = DemucsWindowSeparator.direct(128 * 1025)
            for (i in 0 until m22.capacity()) m22.put(i, reader.float)
            for (i in 0 until hann.capacity()) hann.put(i, reader.float)
            val rhythmReader = ByteBuffer.wrap(rhythmBytes).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until m44.capacity()) m44.put(i, rhythmReader.float)
            val workers = when (performance) { "batterySaver" -> 1; "highPerformance" -> 4; else -> 2 }
            val inferenceThreads = Runtime.getRuntime().availableProcessors().coerceIn(1, workers)
            val mix = OriginalAutoMixModels(modelCue, cueSha, modelDemucs, demucsSha, tables, tablesSha, inferenceThreads).use { original ->
                OriginalModelCache(original, File(context.cacheDir, "original-automix-model-cache"), 512L * 1024 * 1024, cueSha + tablesSha, demucsSha).use { cached ->
                    OriginalTransitionEngine(cached, m22, m44, hann, cancel).render(outgoing, incoming)
                }
            }
            if (cancel.canceled()) throw java.util.concurrent.CancellationException()
            if (!mix.accepted) {
                main.post { result.success(mapOf("accepted" to false, "quality" to mix.quality)) }
                return
            }
            val wave = File(directory, "original-transition.wav")
            OriginalMixWave.write(wave, mix, cancel)
            files.forEach { it.delete() }
            if (cancel.canceled()) throw java.util.concurrent.CancellationException()
            retain = true
            val data = mapOf(
                "accepted" to true, "token" to token, "path" to wave.absolutePath,
                "renderFrames" to mix.frames, "transitionStartFrame" to mix.transitionStartFrame,
                "transitionFrames" to mix.transitionFrames,
                "incomingWarpStart" to mix.incomingWarpStart,
                "incomingWarpEnd" to mix.incomingWarpEnd, "releaseTargetEnd" to mix.releaseTargetEnd,
                "sourceMap" to mix.incomingSourceMap.toList(), "targetMap" to mix.incomingTargetMap.toList(),
                "quality" to mix.quality
            )
            main.post {
                if (cancel.canceled()) {
                    worker.execute { directory.deleteRecursively() }
                    result.error("CANCELED", "Original AutoMix request is obsolete", null)
                } else result.success(data)
            }
        } catch (e: Throwable) {
            // Graceful non-activation. Never publish media paths or secrets in errors.
            main.post { result.error(if (cancel.canceled()) "CANCELED" else "UNAVAILABLE",
                "Original AutoMix unavailable on this input or device", null) }
        } finally {
            if (!retain) directory.deleteRecursively()
        }
    }

    fun dispose() {
        generation.incrementAndGet()
        channel.setMethodCallHandler(null)
        // A leased WAV may still be playing through the background audio service.
        // Only explicit discard or old-cache pruning removes completed leases.
        worker.shutdown()
    }
}
