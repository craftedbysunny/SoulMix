package com.soulstream.app.automix
import java.io.ByteArrayInputStream
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.CancellationException

private fun sha(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it.toInt() and 255) }
fun main() {
    val dir = Files.createTempDirectory("soulmix-model-test").toFile()
    try {
        val first = "first model part".toByteArray(); val second = "second model part".toByteArray()
        val joined = first + second
        val one = OptionalModelDownload.Part("part1", first.size.toLong(), sha(first))
        val two = OptionalModelDownload.Part("part2", second.size.toLong(), sha(second))
        val model = OptionalModelDownload.Model("model.onnx", joined.size.toLong(), sha(joined), listOf(one, two))
        val calls = mutableListOf<String>(); val progress = mutableListOf<Long>()
        val open: (OptionalModelDownload.Part) -> java.io.InputStream = { part ->
            calls += part.name; ByteArrayInputStream(if (part == one) first else second)
        }
        check(!File(dir, model.name).exists() && calls.isEmpty())
        OptionalModelDownload.install(dir, listOf(model), open, { false }, { progress += it })
        check(File(dir, model.name).readBytes().contentEquals(joined))
        check(calls == listOf("part1", "part2") && progress.last() == joined.size.toLong())
        check(progress.zipWithNext().all { (a,b) -> a <= b })
        calls.clear()
        OptionalModelDownload.install(dir, listOf(model), open, { false }, {})
        check(calls.isEmpty()) // no repeated network requests for verified files
        File(dir, model.name).delete()
        val corrupted = runCatching {
            OptionalModelDownload.install(dir, listOf(model), { ByteArrayInputStream(ByteArray(it.size.toInt())) }, { false }, {})
        }
        check(corrupted.isFailure && !File(dir,model.name).exists() && !File(dir,"${model.name}.partial").exists())
        var cancel = false
        val canceled = runCatching {
            OptionalModelDownload.install(dir, listOf(model), open, { cancel }, { if(it>0) cancel=true })
        }
        check(canceled.exceptionOrNull() is CancellationException)
        check(!File(dir,model.name).exists() && !File(dir,"${model.name}.partial").exists())
        OptionalModelDownload.install(dir, listOf(model), open, { false }, {})
        check(File(dir, model.name).readBytes().contentEquals(joined))
        println("Optional model downloader: opt-in, two-part assembly, integrity, retry, cancellation and verified reuse passed")
    } finally { dir.deleteRecursively() }
}
