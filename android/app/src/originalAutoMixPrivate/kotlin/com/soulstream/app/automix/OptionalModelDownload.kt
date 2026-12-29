package com.soulstream.app.automix

import java.io.File
import java.io.InputStream
import java.security.MessageDigest
import java.util.concurrent.CancellationException

/** Downloads only explicitly requested, pinned model parts. No Android/network
 * dependencies here so checksum, cancellation and recovery can be unit tested. */
internal object OptionalModelDownload {
    data class Part(val name: String, val size: Long, val sha: String)
    data class Model(val name: String, val size: Long, val sha: String, val parts: List<Part>)
    private val hashPattern = Regex("[a-f0-9]{64}")
    private val filenamePattern = Regex("[a-zA-Z0-9][a-zA-Z0-9._-]*")
    private fun valid(name: String, size: Long, sha: String) =
        filenamePattern.matches(name) && size > 0 && hashPattern.matches(sha)
    private fun digest(bytes: ByteArray) = bytes.joinToString("") { "%02x".format(it.toInt() and 255) }
    fun sha256(file: File, canceled: () -> Boolean): String {
        val hash = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { src ->
            val buffer = ByteArray(1024 * 1024)
            while (true) {
                if (canceled()) throw CancellationException()
                val n = src.read(buffer)
                if (n < 0) break
                hash.update(buffer, 0, n)
            }
        }
        return digest(hash.digest())
    }
    fun validFile(file: File, model: Model, canceled: () -> Boolean): Boolean =
        file.isFile && file.length() == model.size && sha256(file, canceled) == model.sha

    fun install(
        directory: File,
        models: List<Model>,
        open: (Part) -> InputStream,
        canceled: () -> Boolean,
        progress: (Long) -> Unit
    ) {
        require(models.isNotEmpty() && models.map { it.name }.distinct().size == models.size)
        for (model in models) {
            require(valid(model.name, model.size, model.sha) && model.parts.isNotEmpty())
            require(model.parts.all { valid(it.name, it.size, it.sha) && it.size <= 100L * 1024 * 1024 })
            require(model.parts.map { it.name }.distinct().size == model.parts.size &&
                model.parts.sumOf { it.size } == model.size)
        }
        require(directory.isDirectory || directory.mkdirs())
        var completed = 0L
        val total = models.sumOf { it.size }
        // Account for partial models left by a previous canceled attempt.
        val missing = models.filterNot { validFile(File(directory, it.name), it, canceled) }
        require(directory.usableSpace >= missing.sumOf { it.size } + 80_000_000L) {
            "Not enough storage for AutoMix models"
        }
        progress(0L)
        for (model in models) {
            if (canceled()) throw CancellationException()
            val target = File(directory, model.name)
            if (validFile(target, model, canceled)) {
                completed += model.size; progress(completed); continue
            }
            val partial = File(directory, "${model.name}.partial")
            partial.delete()
            val fullHash = MessageDigest.getInstance("SHA-256")
            var modelBytes = 0L
            try {
                partial.outputStream().buffered().use { dst ->
                    val buffer = ByteArray(128 * 1024)
                    for (part in model.parts) {
                        if (canceled()) throw CancellationException()
                        val partHash = MessageDigest.getInstance("SHA-256")
                        var partBytes = 0L
                        open(part).use { src ->
                            while (true) {
                                if (canceled()) throw CancellationException()
                                val n = src.read(buffer)
                                if (n < 0) break
                                partBytes += n; modelBytes += n
                                require(partBytes <= part.size && modelBytes <= model.size) {
                                    "Model download exceeded expected size"
                                }
                                partHash.update(buffer, 0, n); fullHash.update(buffer, 0, n)
                                dst.write(buffer, 0, n)
                                progress(completed + modelBytes)
                            }
                        }
                        require(partBytes == part.size && digest(partHash.digest()) == part.sha) {
                            "AutoMix model part failed integrity check"
                        }
                    }
                }
                if (canceled()) throw CancellationException()
                require(modelBytes == model.size && digest(fullHash.digest()) == model.sha) {
                    "AutoMix model failed integrity check"
                }
                if (target.exists()) require(target.delete())
                require(partial.renameTo(target))
                completed += model.size; progress(completed)
            } finally { partial.delete() }
        }
        check(completed == total)
    }
}
