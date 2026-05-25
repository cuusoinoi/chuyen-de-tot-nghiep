// Fallback: xuất dot CPG14 khi CPG đã nạp trong Joern shell (UI / console).
// Pipeline mặc định dùng headless: joern_export_dots_template.sc + run_joern_pipeline.py
//
//   joern ... --script scripts/joern/joern_export_dots_template.sc
//
// Chỉ dùng file này nếu headless lỗi và bạn đã importCode thủ công:
//   > importCode("path/to/data/interim/joern_java")
//   > :load scripts/joern/export_method_cpg14.sc
//
// Thư mục đích: -Djoern.out=data/interim/joern_dots hoặc mặc định data/interim/joern_dots

import io.shiftleft.semanticcpg.language._
import java.nio.file.{Files, Paths}

val outRoot = Paths.get(System.getProperty("joern.out", "data/interim/joern_dots"))
Files.createDirectories(outRoot)

val methods = cpg.method
  .filename(".*\\.java")
  .nameNot("<init>")
  .l
  .groupBy(_.filename)

methods.foreach { case (fn, ms) =>
  val path = Paths.get(fn)
  val base = path.getFileName.toString.stripSuffix(".java")
  ms.headOption.foreach { m =>
    try {
      val dots = m.dotCpg14.l
      if (dots.nonEmpty) {
        Files.writeString(outRoot.resolve(base + ".dot"), dots.head)
        println("wrote " + base + ".dot")
      }
    } catch {
      case e: Throwable => println("skip " + base + ": " + e.getMessage)
    }
  }
}
println("done → " + outRoot.toString)
