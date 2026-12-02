/** Word 公式（OMML）注册表。编号与正文“式（2-1）”一致。 */
const {
  Math, MathRun, MathFraction, MathSubScript, MathSuperScript, MathSum,
} = require("docx");

const mr = (text) => new MathRun(text);
const msub = (base, sub) => new MathSubScript({
  children: [typeof base === "string" ? mr(base) : base],
  subScript: [typeof sub === "string" ? mr(sub) : sub],
});
const msup = (base, sup) => new MathSuperScript({
  children: [typeof base === "string" ? mr(base) : base],
  superScript: [typeof sup === "string" ? mr(sup) : sup],
});
const frac = (numerator, denominator) => new MathFraction({ numerator, denominator });
const sum = (body, subScript, superScript) => new MathSum({ children: body, subScript, superScript });

const FORMULAS = {
  "2-1": new Math({ children: [mr("w(t,d) = (1 + log tf(t,d)) · idf(t)")] }),
  "2-2": new Math({ children: [
    msub("v", "d"), mr(" = "),
    frac([msub("w", "d")], [mr("‖"), msub("w", "d"), mr("‖₂")]),
  ] }),
  "2-3": new Math({ children: [
    mr("cos(x,y) = "),
    frac([mr("x·y")], [mr("‖x‖₂‖y‖₂")]),
  ] }),
  "2-4": new Math({ children: [
    mr("P@10(s) = "),
    frac(
      [mr("|{i ∈ "), msub("L", "s"), mr(" : "), msub("rel", "i"), mr(" ≥ 1}|")],
      [mr("min(10, |"), msub("L", "s"), mr("|)")]
    ),
  ] }),
  "2-5": new Math({ children: [
    msub("gain", "i"), mr(" = "), msup("2", msub("rel", "i")), mr(" − 1"),
  ] }),
  "2-6": new Math({ children: [
    mr("DCG@10(s) = "),
    sum(
      [frac([msub("gain", "i")], [mr("log₂(i+1)")])],
      [mr("i=1")],
      [mr("|"), msub("L", "s"), mr("|")]
    ),
  ] }),
  "2-7": new Math({ children: [
    mr("NDCG@10(s) = "),
    frac([mr("DCG@10(s)")], [mr("IDCG@10(s)")]),
  ] }),
  "2-8": new Math({ children: [
    mr("Coverage = "),
    frac(
      [mr("|"), msub("∪", "s"), mr(" "), msub("Top10", "s"), mr("|")],
      [mr("N")]
    ),
  ] }),
  "2-9": new Math({ children: [
    mr("Diversity = "), frac([mr("1")], [mr("|S|")]),
    sum([
      frac(
        [mr("2")],
        [mr("|"), msub("L", "s"), mr("|(|"), msub("L", "s"), mr("|−1)")]
      ),
      sum(
        [mr("(1 − cos("), msub("v", "i"), mr(", "), msub("v", "j"), mr("))")],
        [mr("1≤i<j≤|"), msub("L", "s"), mr("|")]
      ),
    ], [mr("s∈S")]),
  ] }),
  "4-1": new Math({ children: [
    mr("J(A,B) = "), frac([mr("|A∩B|")], [mr("|A∪B|")]),
  ] }),
  "4-2": new Math({ children: [
    mr("HHI = "),
    sum(
      [msup(msub("s", "j"), "2"), mr(" × 10000")],
      [mr("j=1")],
      [mr("m")]
    ),
  ] }),
  "4-3": new Math({ children: [
    mr("CR10 = "), sum([msub("s", "j")], [mr("j=1")], [mr("10")]),
  ] }),
};

module.exports = { FORMULAS };
