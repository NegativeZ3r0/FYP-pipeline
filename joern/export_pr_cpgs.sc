// Joern 2.0.x (OverflowDB / Scala 3) script: Diff-scoped CPG extraction & bidirectional taint slicing
// Exports MegaVul-compatible function JSON graphs + taint path summaries for PR-modified C/C++ functions.
//
// Invocation:
//   joern --script joern/export_pr_cpgs.sc \
//     --param cpgFile=/tmp/staged/cpg.bin \
//     --param manifestFile=/tmp/staged/manifest.json \
//     --param outDir=/tmp/staged/cpg_out \
//     --param sliceMode=auto \
//     --param sliceNodeThreshold=800 \
//     --param maxNodes=2000

import io.shiftleft.codepropertygraph.generated.EdgeTypes
import io.shiftleft.codepropertygraph.generated.nodes.{
  Block => CpgBlock,
  Call => CpgCall,
  Method => CpgMethod,
  MethodParameterIn => CpgMethodParameterIn,
  MethodReturn => CpgMethodReturn,
  StoredNode => CpgStoredNode
}
import io.shiftleft.semanticcpg.language._
import overflowdb.Edge
import java.io.{File, PrintWriter}
import java.nio.file.{Files, Paths}
import scala.collection.mutable
import scala.jdk.CollectionConverters._
import scala.jdk.OptionConverters._

// Traditional C/C++ vulnerability sink categories
val MEMORY_COPY_SINKS: Set[String] = Set(
  "strcpy", "strncpy", "strcat", "strncat", "sprintf", "vsprintf", "snprintf",
  "gets", "memcpy", "memmove", "memset", "bcopy", "scanf", "sscanf", "fscanf",
  "fgets", "read", "recv", "recvfrom"
)

val HEAP_SINKS: Set[String] = Set(
  "malloc", "calloc", "realloc", "free", "alloca",
  "<operator>.new", "<operator>.arrayNew", "<operator>.delete", "<operator>.arrayDelete",
  "operator new", "operator delete"
)

val FORMAT_AND_CMD_SINKS: Set[String] = Set(
  "printf", "fprintf", "vprintf", "syslog", "system", "popen",
  "execl", "execv", "execve", "execvp"
)

val POINTER_AND_ARRAY_SINKS: Set[String] = Set(
  "<operator>.indirection",
  "<operator>.indirectFieldAccess",
  "<operator>.indexAccess",
  "<operator>.assignment"
)

val ARITHMETIC_OPS: Set[String] = Set(
  "<operator>.addition",
  "<operator>.multiplication",
  "<operator>.assignmentPlus",
  "<operator>.assignmentMultiplication"
)

val ALL_DIRECT_SINKS: Set[String] =
  MEMORY_COPY_SINKS ++ HEAP_SINKS ++ FORMAT_AND_CMD_SINKS

val ALLOWED_EDGE_TYPES: Set[String] = Set(
  "AST", "CFG", "REACHING_DEF", "CALL", "DOMINATE", "POST_DOMINATE",
  "CONTAINS", "REF", "EVAL_TYPE", "ARGUMENT", "PARAMETER_LINK",
  "SOURCE_FILE", "BINDS", "RECEIVER", "CONDITION", "BINDS_TO",
  "INHERITS_FROM", "ALIAS_OF", "TAGGED_BY", "CAPTURE", "CDG"
)

val FORWARD_SLICE_EDGES: Set[String] = Set("REACHING_DEF", "CFG", "CDG", "DOMINATE")
val BACKWARD_SLICE_EDGES: Set[String] = Set("REACHING_DEF", "CDG", "POST_DOMINATE")
val SINK_BACKWARD_EDGES: Set[String] = Set("REACHING_DEF", "CDG", "DOMINATE")

def jsonEscape(s: String): String = {
  if (s == null) return ""
  val sb = new StringBuilder(s.length + 16)
  var i = 0
  while (i < s.length) {
    s.charAt(i) match {
      case '"'  => sb.append("\\\"")
      case '\\' => sb.append("\\\\")
      case '\b' => sb.append("\\b")
      case '\f' => sb.append("\\f")
      case '\n' => sb.append("\\n")
      case '\r' => sb.append("\\r")
      case '\t' => sb.append("\\t")
      case c if c < 0x20 => sb.append(f"\\u${c.toInt}%04x")
      case c => sb.append(c)
    }
    i += 1
  }
  sb.toString()
}

// Lightweight manifest parser for {"files": {"path/to/file.c": [10, 12, 15]}}
def parseManifest(manifestPath: String): Map[String, Set[Int]] = {
  val content = new String(Files.readAllBytes(Paths.get(manifestPath)), "UTF-8")
  val result = mutable.Map.empty[String, Set[Int]]
  val entryRegex = """"([^"]+)"\s*:\s*\[([0-9,\s]*)\]""".r
  for (m <- entryRegex.findAllMatchIn(content)) {
    val fileKey = m.group(1)
    val numsRaw = m.group(2).trim
    val lines =
      if (numsRaw.isEmpty) Set.empty[Int]
      else numsRaw.split(",").map(_.trim).filter(_.nonEmpty).map(_.toInt).toSet
    result(fileKey) = lines
  }
  result.toMap
}

def nodeIntProp(n: CpgStoredNode, key: String): Option[Int] = {
  n.propertyOption(key).toScala.flatMap {
    case i: java.lang.Integer => Some(i.intValue())
    case i: Int               => Some(i)
    case l: java.lang.Long    => Some(l.intValue())
    case _                    => None
  }
}

def nodeStringProp(n: CpgStoredNode, key: String): String = {
  n.propertyOption(key).toScala.map(_.toString).getOrElse("")
}

def nodeBoolProp(n: CpgStoredNode, key: String): Boolean = {
  n.propertyOption(key).toScala.exists {
    case b: java.lang.Boolean => b.booleanValue()
    case b: Boolean           => b
    case _                    => false
  }
}

def nodeLineNumber(n: CpgStoredNode): Option[Int] = nodeIntProp(n, "LINE_NUMBER")
def nodeCode(n: CpgStoredNode): String = nodeStringProp(n, "CODE")
def nodeTypeFullName(n: CpgStoredNode): String = nodeStringProp(n, "TYPE_FULL_NAME")
def nodeIsExternal(n: CpgStoredNode): Boolean = nodeBoolProp(n, "IS_EXTERNAL")
def nodeArgumentIndex(n: CpgStoredNode): Option[Int] = nodeIntProp(n, "ARGUMENT_INDEX")

def isSinkCall(n: CpgStoredNode): Boolean = n match {
  case c: CpgCall =>
    val name = c.name
    if (ALL_DIRECT_SINKS.contains(name)) true
    else if (POINTER_AND_ARRAY_SINKS.contains(name)) {
      if (name == "<operator>.assignment") {
        c.argument.exists(a => nodeTypeFullName(a).contains("*")) || nodeTypeFullName(c).contains("*")
      } else {
        true
      }
    } else if (ARITHMETIC_OPS.contains(name)) {
      // Integer overflow feed: arithmetic flowing into allocation or copy size arguments
      c.out(EdgeTypes.REACHING_DEF, EdgeTypes.AST, EdgeTypes.ARGUMENT).asScala.exists {
        case parentCall: CpgCall =>
          MEMORY_COPY_SINKS.contains(parentCall.name) || HEAP_SINKS.contains(parentCall.name)
        case _ => false
      }
    } else false
  case _ => false
}

def expandMegaVulContext(
  method: CpgMethod,
  baseNodes: Set[CpgStoredNode],
  maxNodes: Int
): Set[CpgStoredNode] = {
  val expanded = mutable.LinkedHashSet.empty[CpgStoredNode]
  expanded ++= baseNodes

  def tryAdd(node: CpgStoredNode): Unit = {
    if (expanded.size < maxNodes && !expanded.contains(node)) {
      expanded += node
    }
  }

  // Enclosing NAMESPACE_BLOCK and FILE context (present in MegaVul standalone-file exports)
  for (p <- method.inE(EdgeTypes.AST).asScala) {
    p.outNode() match {
      case ns: CpgStoredNode => tryAdd(ns)
      case _ =>
    }
  }
  for (sf <- method.outE(EdgeTypes.SOURCE_FILE).asScala) {
    sf.inNode() match {
      case f: CpgStoredNode => tryAdd(f)
      case _ =>
    }
  }

  // 1-hop EVAL_TYPE (TYPE nodes), CALL (external/internal callee METHOD stubs -> restores isExternal),
  // and PARAMETER_LINK (METHOD_PARAMETER_OUT)
  val contextEdges = Set(EdgeTypes.EVAL_TYPE, EdgeTypes.CALL, EdgeTypes.PARAMETER_LINK)
  for (n <- baseNodes if expanded.size < maxNodes) {
    for (edge <- n.outE().asScala if contextEdges.contains(edge.label)) {
      edge.inNode() match {
        case target: CpgStoredNode => tryAdd(target)
        case _ =>
      }
    }
  }

  expanded.toSet
}

def collectMethodNodes(method: CpgMethod): Set[CpgStoredNode] = {
  val visited = mutable.LinkedHashSet.empty[CpgStoredNode]
  val queue = mutable.Queue[CpgStoredNode](method)
  visited += method
  while (queue.nonEmpty) {
    val curr = queue.dequeue()
    val children = curr.out(EdgeTypes.AST, EdgeTypes.CONTAINS).asScala.collect {
      case sn: CpgStoredNode => sn
    }.toList
    for (child <- children) {
      if (!visited.contains(child) && !child.isInstanceOf[CpgMethod]) {
        visited += child
        queue.enqueue(child)
      }
    }
  }
  visited.toSet
}

def bfsTraverse(
  seeds: Set[CpgStoredNode],
  scope: Set[CpgStoredNode],
  allowedEdges: Set[String],
  forward: Boolean,
  maxDepth: Int
): Map[CpgStoredNode, Int] = {
  val dist = mutable.Map.empty[CpgStoredNode, Int]
  val queue = mutable.Queue[(CpgStoredNode, Int)]()
  for (s <- seeds if scope.contains(s)) {
    dist(s) = 0
    queue.enqueue((s, 0))
  }
  while (queue.nonEmpty) {
    val (curr, d) = queue.dequeue()
    if (d < maxDepth) {
      val edgeIter = if (forward) curr.outE() else curr.inE()
      for (edge <- edgeIter.asScala) {
        if (allowedEdges.contains(edge.label)) {
          val rawNext = if (forward) edge.inNode() else edge.outNode()
          rawNext match {
            case nextNode: CpgStoredNode if scope.contains(nextNode) && !dist.contains(nextNode) =>
              dist(nextNode) = d + 1
              queue.enqueue((nextNode, d + 1))
            case _ =>
          }
        }
      }
    }
  }
  dist.toMap
}

def extractTaintPaths(
  seedA: Set[CpgStoredNode],
  seedB: Set[CpgStoredNode],
  scope: Set[CpgStoredNode],
  maxPaths: Int = 8,
  maxHops: Int = 10
): List[List[CpgStoredNode]] = {
  val paths = mutable.ListBuffer.empty[List[CpgStoredNode]]
  if (seedA.isEmpty || seedB.isEmpty) return Nil

  val pathEdges = Set("REACHING_DEF", "ARGUMENT", "CFG", "CDG")
  for (start <- seedA.take(20) if paths.size < maxPaths) {
    val queue = mutable.Queue[List[CpgStoredNode]](List(start))
    val visited = mutable.Set[CpgStoredNode](start)
    while (queue.nonEmpty && paths.size < maxPaths) {
      val path = queue.dequeue()
      val curr = path.last
      if (path.size > 1 && seedB.contains(curr)) {
        paths += path
      } else if (path.size <= maxHops) {
        for (edge <- curr.outE().asScala if pathEdges.contains(edge.label)) {
          edge.inNode() match {
            case nxt: CpgStoredNode if scope.contains(nxt) && !visited.contains(nxt) =>
              visited += nxt
              queue.enqueue(path :+ nxt)
            case _ =>
          }
        }
      }
    }
  }
  paths.toList
}

def sliceMethodGraph(
  method: CpgMethod,
  scope: Set[CpgStoredNode],
  modifiedLines: Set[Int],
  maxNodes: Int
): (Set[CpgStoredNode], List[List[CpgStoredNode]], Boolean) = {
  // Seed Set A: Diff anchors (exact modified lines, fallback to +-2 context lines)
  var seedA = scope.filter(n => nodeLineNumber(n).exists(modifiedLines.contains))
  if (seedA.isEmpty) {
    val expandedLines = modifiedLines.flatMap(l => (l - 2) to (l + 2))
    seedA = scope.filter(n => nodeLineNumber(n).exists(expandedLines.contains))
  }
  if (seedA.isEmpty) {
    seedA = Set(method)
  }

  // Seed Set B: C/C++ vulnerability sinks inside the method
  val allSinks = scope.filter(isSinkCall)

  // Bidirectional traversal from Seed Set A
  val fwdFromA = bfsTraverse(seedA, scope, FORWARD_SLICE_EDGES, forward = true, maxDepth = 12)
  val bwdFromA = bfsTraverse(seedA, scope, BACKWARD_SLICE_EDGES, forward = false, maxDepth = 12)

  // Sinks reachable from or impacting modified lines
  val relevantSinks = allSinks.filter(s => fwdFromA.contains(s) || bwdFromA.contains(s) || seedA.contains(s))
  val activeSinks = if (relevantSinks.nonEmpty) relevantSinks else allSinks

  // Backward traversal from active sinks to capture sources & guards
  val bwdFromB = bfsTraverse(activeSinks, scope, SINK_BACKWARD_EDGES, forward = false, maxDepth = 12)

  // Combine distance scores (lower = higher priority)
  val distMap = mutable.Map.empty[CpgStoredNode, Int]
  def recordDist(m: Map[CpgStoredNode, Int]): Unit = {
    for ((n, d) <- m) {
      distMap(n) = distMap.get(n).map(prev => math.min(prev, d)).getOrElse(d)
    }
  }
  recordDist(fwdFromA)
  recordDist(bwdFromA)
  recordDist(bwdFromB)

  // Structural integrity: always retain METHOD, METHOD_PARAMETER_IN, METHOD_RETURN, top BLOCK
  val structural = scope.filter {
    case _: CpgMethod | _: CpgMethodParameterIn | _: CpgMethodReturn => true
    case b: CpgBlock if b.in(EdgeTypes.AST).asScala.exists(_ == method) => true
    case _ => false
  }
  for (s <- structural) {
    distMap(s) = 0
  }

  // AST closure: immediate AST parent and child subtrees for every retained statement
  val astClosure = mutable.Map.empty[CpgStoredNode, Int]
  for ((n, d) <- distMap) {
    for (p <- n.inE(EdgeTypes.AST).asScala) {
      p.outNode() match {
        case pn: CpgStoredNode if scope.contains(pn) && !distMap.contains(pn) =>
          astClosure(pn) = math.min(astClosure.getOrElse(pn, Int.MaxValue), d + 1)
        case _ =>
      }
    }
    for (c <- n.outE(EdgeTypes.AST).asScala) {
      c.inNode() match {
        case cn: CpgStoredNode if scope.contains(cn) && !distMap.contains(cn) =>
          astClosure(cn) = math.min(astClosure.getOrElse(cn, Int.MaxValue), d + 1)
        case _ =>
      }
    }
  }
  for ((n, d) <- astClosure) {
    distMap(n) = d
  }

  // Enforce hard cap <= maxNodes prioritized by hop distance
  val sortedNodes = distMap.toList.sortBy { case (n, d) => (d, n.id()) }
  val selected = sortedNodes.take(maxNodes).map(_._1).toSet
  val taintPaths = extractTaintPaths(seedA, activeSinks, selected)
  (selected, taintPaths, true)
}

@main def exec(
  cpgFile: String,
  manifestFile: String,
  outDir: String,
  sliceMode: String = "auto",
  sliceNodeThreshold: Int = 800,
  maxNodes: Int = 2000
): Unit = {
  importCpg(cpgFile)
  // Compute REACHING_DEF data-flow edges to match MegaVul CPGs
  run.ossdataflow

  val manifest = parseManifest(manifestFile)
  val outDirFile = new File(outDir)
  outDirFile.mkdirs()

  var exportedCount = 0

  for (method <- cpg.method.internal.l) {
    val name = method.name
    if (name != "<global>" && !name.startsWith("<operator>")) {
      val fileName = method.filename.replace("\\", "/")
      val matchedEntry = manifest.find { case (relPath, _) =>
        val normKey = relPath.replace("\\", "/")
        fileName == normKey || fileName.endsWith("/" + normKey) || normKey.endsWith("/" + fileName)
      }

      matchedEntry.foreach { case (relPath, modLines) =>
        val startLine = nodeLineNumber(method).getOrElse(-1)
        val endLine = nodeIntProp(method, "LINE_NUMBER_END").getOrElse(startLine)
        val overlaps = modLines.exists(l => l >= startLine && l <= endLine)

        if (overlaps && startLine > 0) {
          val fullScope = collectMethodNodes(method)
          val totalNodes = fullScope.size

          val shouldSlice = sliceMode.toLowerCase match {
            case "always" => true
            case "never"  => totalNodes > maxNodes
            case _        => totalNodes > sliceNodeThreshold || totalNodes > maxNodes
          }

          val (coreNodes, taintPaths, wasSliced) =
            if (shouldSlice) {
              sliceMethodGraph(method, fullScope, modLines, maxNodes)
            } else {
              val seedA = fullScope.filter(n => nodeLineNumber(n).exists(modLines.contains))
              val sinks = fullScope.filter(isSinkCall)
              val paths = extractTaintPaths(seedA, sinks, fullScope)
              (fullScope, paths, false)
            }
          val selectedNodes = expandMegaVulContext(method, coreNodes, maxNodes)

          if (selectedNodes.size >= 3) {
            val selectedIds = selectedNodes.map(_.id())
            val nodesJson = selectedNodes.toList.sortBy(_.id()).map { n =>
              val lineJson = nodeLineNumber(n).map(_.toString).getOrElse("null")
              val argJson = nodeArgumentIndex(n).map(_.toString).getOrElse("null")
              s"""{"id":${n.id()},"_label":"${jsonEscape(n.label)}","code":"${jsonEscape(nodeCode(n))}","lineNumber":$lineJson,"typeFullName":"${jsonEscape(nodeTypeFullName(n))}","isExternal":${nodeIsExternal(n)},"argumentIndex":$argJson}"""
            }

            val edgesBuf = mutable.ListBuffer.empty[String]
            var reachingDefCount = 0
            for (n <- selectedNodes) {
              for (edge <- n.outE().asScala) {
                val etype = edge.label
                if (ALLOWED_EDGE_TYPES.contains(etype)) {
                  edge.inNode() match {
                    case dstNode: CpgStoredNode if selectedIds.contains(dstNode.id()) =>
                      if (etype == "REACHING_DEF") reachingDefCount += 1
                      val variableOpt = edge.propertyOption("VARIABLE").toScala.map(_.toString).getOrElse("")
                      edgesBuf += s"""{"inNode":${dstNode.id()},"outNode":${n.id()},"etype":"${jsonEscape(etype)}","variable":"${jsonEscape(variableOpt)}"}"""
                    case _ =>
                  }
                }
              }
            }

            val taintPathsJson = taintPaths.map { path =>
              val steps = path.map { n =>
                val ln = nodeLineNumber(n).map(_.toString).getOrElse("null")
                s"""{"id":${n.id()},"_label":"${jsonEscape(n.label)}","lineNumber":$ln,"code":"${jsonEscape(nodeCode(n))}"}"""
              }
              s"""[${steps.mkString(",")}]"""
            }

            val safeName = name.replaceAll("[^A-Za-z0-9_.-]", "_")
            val outFile = new File(outDirFile, f"func_${exportedCount}%04d_${safeName}_L${startLine}.json")
            val pw = new PrintWriter(outFile, "UTF-8")
            try {
              pw.println("{")
              pw.println(
                s"""  "metadata": {"file_path": "${jsonEscape(relPath)}", "function_name": "${jsonEscape(name)}", "full_name": "${jsonEscape(method.fullName)}", "start_line": $startLine, "end_line": $endLine, "total_method_nodes": $totalNodes, "exported_nodes": ${selectedNodes.size}, "was_sliced": $wasSliced, "slice_mode": "${jsonEscape(sliceMode)}", "reaching_def_edges": $reachingDefCount},"""
              )
              pw.println(s"""  "nodes": [${nodesJson.mkString(",")}],""")
              pw.println(s"""  "edges": [${edgesBuf.mkString(",")}],""")
              pw.println(s"""  "taint_paths": [${taintPathsJson.mkString(",")}]""")
              pw.println("}")
            } finally {
              pw.close()
            }
            exportedCount += 1
          }
        }
      }
    }
  }

  println(s"[export_pr_cpgs] Exported $exportedCount modified C/C++ function CPG(s) to $outDir")
}
