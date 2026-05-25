// Headless: import Java sources → export CPG14 DOT per .java file
// Python sets JOERN_JAVA_DIR, JOERN_OUT; optional JOERN_PROJECT (default INFER_SRC)

import io.shiftleft.semanticcpg.language._
import java.nio.file.{Files, Paths}
import scala.util.Try

def pathFromEnvOrProp(envKey: String, propKey: String, default: String): String = {
  val e = System.getenv(envKey)
  if (e != null && e.trim.nonEmpty) e.trim
  else System.getProperty(propKey, default)
}

def normalizeDir(p: String): String =
  Paths.get(p).toAbsolutePath.normalize().toString.replace('\\', '/')

def projectName: String = {
  val e = System.getenv("JOERN_PROJECT")
  if (e != null && e.trim.nonEmpty) e.trim
  else System.getProperty("joern.project", "INFER_SRC")
}

def dropProject(name: String): Unit = {
  try {
    delete(name)
    println(s"[joern_export_dots_template] deleted old project: $name")
  } catch {
    case _: Throwable => // project may not exist
  }
}

def importJavaDir(dir: String, proj: String): Unit = {
  val d = normalizeDir(dir)
  println(s"[joern_export_dots_template] importCode: $d -> project '$proj'")
  dropProject(proj)
  importCode(d, proj)
  workspace.setActiveProject(proj)
  println("[joern_export_dots_template] importCode OK")
}

val javaDir = normalizeDir(pathFromEnvOrProp("JOERN_JAVA_DIR", "joern.java.dir", "data/interim/joern_java"))
val outRoot = Paths.get(normalizeDir(pathFromEnvOrProp("JOERN_OUT", "joern.out", "data/interim/joern_dots")))
Files.createDirectories(outRoot)

val proj = projectName
importJavaDir(javaDir, proj)

// Bật nếu phiên bản Joern có pass OSS dataflow:
// try { run.ossdataflow } catch { case e: Throwable => println("skip ossdataflow: " + e.getMessage) }

def javaBasenamesInDir(dir: String): Set[String] = {
  val d = new java.io.File(dir)
  if (!d.isDirectory) Set.empty
  else
    Option(d.listFiles()).getOrElse(Array.empty[java.io.File])
      .filter(f => f.isFile && f.getName.endsWith(".java"))
      .map(_.getName.stripSuffix(".java"))
      .toSet
}

val expectedStems = javaBasenamesInDir(javaDir)
println(s"[joern_export_dots_template] java files in dir: ${expectedStems.size}")

var methodsByFile = cpg.method
  .filename(".*\\.java")
  .nameNot("<init>")
  .l
  .groupBy(_.filename)

if (methodsByFile.isEmpty) {
  println("[joern_export_dots_template] WARN: no methods with .java filename; fallback all methods")
  methodsByFile = cpg.method.nameNot("<init>").l.groupBy(_.filename)
}

val totalFiles = if (expectedStems.nonEmpty) expectedStems.size else methodsByFile.size
println(s"[joern_export_dots_template] export DOT: 0 / $totalFiles files (cpg method groups: ${methodsByFile.size})")

var exported = 0
def writeDotForStem(stem: String, m: io.shiftleft.codepropertygraph.generated.nodes.Method): Unit = {
  try {
    val dots = m.dotCpg14.l
    if (dots.nonEmpty) {
      Files.writeString(outRoot.resolve(stem + ".dot"), dots.head)
      exported += 1
      println(s"[progress] wrote $stem.dot ($exported)")
    } else {
      println(s"skip $stem: dotCpg14 empty")
    }
  } catch {
    case e: Throwable => println(s"skip $stem: ${e.getMessage}")
  }
}

if (expectedStems.nonEmpty) {
  expectedStems.foreach { stem =>
    val hit = methodsByFile.find { case (fn, _) =>
      Paths.get(fn).getFileName.toString.stripSuffix(".java") == stem
    }
    hit match {
      case Some((_, ms)) =>
        ms.headOption.foreach(m => writeDotForStem(stem, m))
      case None =>
        println(s"skip $stem: no matching method in CPG")
    }
  }
} else {
  methodsByFile.foreach { case (fn, ms) =>
    val stem = Paths.get(fn).getFileName.toString.stripSuffix(".java")
    ms.headOption.foreach(m => writeDotForStem(stem, m))
  }
}

println(s"done DOT -> $outRoot ($exported written)")
