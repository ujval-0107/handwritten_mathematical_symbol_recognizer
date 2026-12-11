from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Dict


@dataclass(frozen=True)
class SymbolDetails:
    name: str
    domain: str
    significance: str
    usage: str
    example: str


DEFAULT_SYMBOL_INFO_PATH = Path(__file__).resolve().parent / "symbol_info.json"

_FONT_COMMANDS = {
    "mathcal": ("Calligraphic Letter", "Linear Algebra, Probability & Functional Analysis"),
    "mathfrak": ("Fraktur (Gothic) Symbol", "Abstract Algebra & Lie Theory"),
    "mathscr": ("Script Letter", "Analysis, Topology & Physics"),
    "mathbb": ("Blackboard Bold Symbol", "Number Systems & Probability"),
    "mathds": ("Double-Struck Symbol", "Number Systems, Probability & Indicator Functions"),
}

_SPECIAL_LABELS = {
    "\\celsius": ("Degrees Celsius", "Thermodynamics & Physical Science", "Unit of temperature on the Celsius scale.", "Laboratory measurements, meteorology, and thermal equations.", "T = 25\\,\\celsius"),
    "\\degree": ("Degree Symbol", "Geometry, Trigonometry & Physics", "Measures planar angles (1/360 of a full rotation) or temperature.", "Angular bearings, latitude/longitude, and rotational geometry.", "\\theta = 90\\degree"),
    "\\ohm": ("Ohm Unit Symbol", "Electrical Engineering & Physics", "SI unit of electrical resistance equal to one volt per ampere.", "Circuit analysis, Ohm's law, and impedance calculations.", "R = \\frac{V}{I}\\,\\ohm"),
    "\\angle": ("Angle Symbol", "Euclidean Geometry", "Denotes the geometric angle formed between two rays meeting at a vertex.", "Triangle theorems, polygon interior angles, and phasor notation.", "\\angle ABC = 60\\degree"),
    "\\sphericalangle": ("Spherical Angle", "3D Geometry & Navigation", "Represents an angle measured on the surface of a sphere.", "Geodesy, astronomy, and spherical trigonometry.", "\\sphericalangle(\\mathbf{u}, \\mathbf{v})"),
    "\\prime": ("Prime / Derivative Mark", "Calculus & Geometry", "Indicates the first derivative of a function or a transformed geometric point.", "Differential equations, coordinates (x'), and arcminute units.", "f'(x) = \\frac{df}{dx}"),
    "\\neg": ("Logical Negation (NOT)", "Propositional & Predicate Logic", "Inverts the truth value of a logical proposition.", "Boolean algebra, De Morgan's laws, and formal proofs.", "\\neg(P \\land Q) \\equiv \\neg P \\lor \\neg Q"),
    "\\wedge": ("Logical Conjunction / Wedge Product", "Logic & Differential Geometry", "Represents logical AND or the exterior wedge product of differential forms.", "Boolean expressions, differential k-forms, and lattice meets.", "P \\wedge Q, \\quad dx \\wedge dy"),
    "\\vee": ("Logical Disjunction / Join", "Logic & Lattice Theory", "Represents logical OR or the least upper bound (join) in a lattice.", "Boolean satisfiability, predicate logic, and order lattices.", "P \\vee Q"),
    "\\therefore": ("Therefore Sign", "Mathematical Proofs & Logic", "Introduces a logical conclusion deduced from preceding statements.", "Step-by-step derivations, geometry proofs, and syllogisms.", "x = y,\\; y = z \\therefore x = z"),
    "\\because": ("Because Sign", "Mathematical Proofs & Logic", "Introduces a justifying premise or reason supporting a statement.", "Compact algebraic and geometric proof annotations.", "x^2 \\ge 0 \\because x \\in \\mathbb{R}"),
    "\\top": ("Top Element / Transpose / Tautology", "Logic, Order Theory & Linear Algebra", "Denotes logical truth (tautology), maximum lattice element, or matrix transpose.", "Boolean logic, poset bounds, and transpose notation.", "A^{\\top} x"),
    "\\bot": ("Bottom Element / Contradiction / Perpendicular", "Logic, Order Theory & Geometry", "Denotes logical falsity, minimum lattice element, or orthogonality.", "Type theory, proof by contradiction, and orthogonal subspaces.", "P \\land \\neg P \\vdash \\bot"),
    "\\models": ("Semantic Entailment / Models", "Mathematical Logic & Model Theory", "States that a structure satisfies a formula or premises semantically entail a conclusion.", "Model checking, formal semantics, and soundness theorems.", "\\Gamma \\models \\varphi"),
    "\\vdash": ("Syntactic Turnstile (Provable)", "Proof Theory & Type Theory", "States that a conclusion is syntactically derivable from a set of assumptions.", "Natural deduction, sequent calculus, and type judgments.", "\\Gamma \\vdash e : \\tau"),
    "\\dashv": ("Left Turnstile / Adjoint", "Category Theory & Logic", "Denotes left/right adjoint functors or reverse syntactic entailment.", "Universal constructions in category theory and dual proofs.", "F \\dashv G"),
    "\\mid": ("Divides / Conditional / Set Builder", "Number Theory, Probability & Set Theory", "Represents integer divisibility, conditional probability, or 'such that' in sets.", "Conditional distributions P(A|B), divisibility a|b, and set comprehension.", "P(A \\mid B), \\quad a \\mid b"),
    "\\nmid": ("Does Not Divide", "Number Theory", "States that the left integer is not a divisor of the right integer.", "Prime factorization proofs and modular arithmetic.", "2 \\nmid 7"),
    "\\sim": ("Similar / Distributed As / Equivalence", "Statistics, Geometry & Algebra", "Indicates a random variable's distribution, asymptotic equivalence, or geometric similarity.", "Probability modeling (X ~ N(0,1)), equivalence relations, and triangles.", "X \\sim \\mathcal{N}(\\mu, \\sigma^2)"),
    "\\simeq": ("Asymptotically Equal / Homeomorphic", "Topology & Analysis", "Indicates topological homeomorphism, homotopy equivalence, or close approximation.", "Algebraic topology and asymptotic curve behavior.", "X \\simeq Y"),
    "\\doteq": ("Approaches / Defined Equal", "Analysis & Applied Math", "Denotes equality in the limit or a rounded numerical equality.", "Limit statements and textbook numerical approximations.", "e \\doteq 2.718"),
    "\\diameter": ("Diameter Symbol", "Geometry & Engineering", "Represents the width of a circle or circular cross-section.", "CAD/engineering drawings and geometric circle specifications.", "d = 2r"),
}


def load_symbol_info(path: str | Path = DEFAULT_SYMBOL_INFO_PATH) -> Dict[str, SymbolDetails]:
    """Load curated symbol metadata JSON into a dictionary of SymbolDetails."""
    json_path = Path(path)
    if not json_path.exists():
        return {}
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    return {
        str(k): SymbolDetails(
            name=str(v["name"]),
            domain=str(v["domain"]),
            significance=str(v["significance"]),
            usage=str(v["usage"]),
            example=str(v["example"]),
        )
        for k, v in raw.items()
    }


def _fallback_symbol_details(latex: str) -> SymbolDetails:
    """Rule-based fallback ensuring every HASYv2 class returns rich, valid metadata."""
    if latex in _SPECIAL_LABELS:
        return SymbolDetails(*_SPECIAL_LABELS[latex])

    # 1. Digits 0-9
    if len(latex) == 1 and latex.isdigit():
        return SymbolDetails(
            name=f"Digit {latex}",
            domain="Arithmetic & Number Theory",
            significance=f"Numerical digit representing the integer value {latex} in base-10 notation.",
            usage="Counting, arithmetic expressions, indexing, and numerical coefficients.",
            example=f"x = {latex}",
        )

    # 2. Single Latin letters (A-Z, a-z)
    if len(latex) == 1 and latex.isalpha():
        case_label = "Uppercase" if latex.isupper() else "Lowercase"
        if latex.isupper():
            return SymbolDetails(
                name=f"{case_label} Latin Letter {latex}",
                domain="Algebra, Matrices & Set Notation",
                significance=f"Typically denotes a matrix, random variable, point, or set named {latex}.",
                usage="Matrix algebra, event names in probability, geometric vertices, and constants.",
                example=f"{latex} \\in \\mathbb{{R}}^{{n \\times n}}",
            )
        return SymbolDetails(
            name=f"{case_label} Latin Letter {latex}",
            domain="Algebra, Calculus & Physics",
            significance=f"Commonly represents a scalar variable, coordinate, index, or function parameter '{latex}'.",
            usage="Algebraic equations, polynomials, coordinate axes, and function arguments.",
            example=f"f({latex}) = {latex}^2 + 1",
        )

    # 3. Font-styled symbols (\mathcal{L}, \mathfrak{A}, \mathscr{F}, \mathbb{1}, \mathds{R})
    font_match = re.fullmatch(r"\\(mathcal|mathfrak|mathscr|mathbb|mathds)\{([A-Za-z0-9]+)\}", latex)
    if font_match:
        cmd, inner = font_match.groups()
        prefix, domain = _FONT_COMMANDS[cmd]
        if inner == "1":
            return SymbolDetails(
                name=f"{prefix} One (Indicator)",
                domain="Probability & Functional Analysis",
                significance="Denotes the indicator function (1 inside a set, 0 outside) or identity matrix.",
                usage="Measure-theoretic expectations, characteristic functions, and identity operators.",
                example=f"{latex}_A(x) = \\begin{{cases}} 1 & x \\in A \\\\ 0 & x \\notin A \\end{{cases}}",
            )
        return SymbolDetails(
            name=f"{prefix} {inner}",
            domain=domain,
            significance=f"Stylized mathematical symbol {inner} used to distinguish spaces, transforms, or algebraic structures.",
            usage="Vector/function spaces, integral transforms, loss functionals, and Lie algebras.",
            example=f"{latex}(f)",
        )

    lower = latex.lower()

    # 4. Arrows & mappings
    if any(tok in lower for tok in ("arrow", "mapsto", "harpoon", "leadsto", "multimap")):
        return SymbolDetails(
            name=f"Mapping / Arrow ({latex})",
            domain="Logic, Functions & Category Theory",
            significance="Denotes directional mapping, logical implication, limit convergence, or morphism flow.",
            usage="Function signatures, state-transition diagrams, chemical reactions, and limit proofs.",
            example=f"A {latex} B",
        )

    # 5. Delimiters, brackets & ellipses
    if any(tok in lower for tok in ("langle", "rangle", "lceil", "rceil", "lfloor", "rfloor", "llbracket", "rrbracket")) or latex in ("[", "]", "|", "\\|"):
        return SymbolDetails(
            name=f"Mathematical Delimiter ({latex})",
            domain="Linear Algebra & Discrete Math",
            significance="Encloses inner products, floor/ceiling rounding, intervals, or vector norms.",
            usage="Bra-ket notation, integer rounding bounds, matrix intervals, and absolute values.",
            example=f"\\langle u, v \\rangle" if "angle" in lower else f"\\lfloor x \\rfloor \\le x \\le \\lceil x \\rceil",
        )

    if "dots" in lower:
        return SymbolDetails(
            name=f"Ellipsis ({latex})",
            domain="Linear Algebra & Series",
            significance="Indicates continuation of a sequence, series, or matrix pattern along an axis.",
            usage="Block matrices, diagonal entries, and multi-term summations.",
            example=f"a_1 + a_2 + {latex} + a_n",
        )

    # 6. Set theory, order relations & binary operators
    if any(tok in lower for tok in ("subset", "supset", "cup", "cap", "uplus", "setminus")):
        return SymbolDetails(
            name=f"Set Relation / Operator ({latex})",
            domain="Set Theory & Topology",
            significance="Expresses containment, combination, or difference between mathematical sets.",
            usage="Formal proofs, event algebra, and topological subspace constructions.",
            example=f"A {latex} B",
        )

    if any(tok in lower for tok in ("prec", "succ", "eq", "less", "gtr", "approx", "asymp", "bowtie", "between")):
        return SymbolDetails(
            name=f"Order / Equivalence Relation ({latex})",
            domain="Order Theory, Analysis & Complexity",
            significance="Compares two mathematical objects under a partial order, equivalence, or asymptotic relation.",
            usage="Algorithmic complexity ordering, preference relations, and convex optimization.",
            example=f"x {latex} y",
        )

    if any(tok in lower for tok in ("plus", "times", "star", "ast", "bullet", "diamond", "box", "circle", "lhd", "triangle", "wr", "amalg", "parr", "with")):
        return SymbolDetails(
            name=f"Binary Algebraic Operator ({latex})",
            domain="Abstract Algebra & Category Theory",
            significance="Combines two operands under a generalized algebraic, group, or tensor operation.",
            usage="Direct sums, tensor/semidirect products, convolution, and linear logic.",
            example=f"A {latex} B",
        )

    # 7. Typographic / Special accents & remaining HASYv2 glyphs
    clean_label = latex.lstrip("\\")
    return SymbolDetails(
        name=f"Special Symbol ({clean_label})",
        domain="Mathematical & Scientific Notation",
        significance=f"Specialized LaTeX symbol '{latex}' used for domain-specific notation or text-math annotation.",
        usage="Specialized scientific formulas, symbolic diagrams, and technical typesetting.",
        example=f"x\\;{latex}\\;y" if latex.startswith("\\") else latex,
    )


def get_symbol_details(latex: str, symbol_info: Dict[str, SymbolDetails]) -> SymbolDetails:
    """Look up symbol metadata in symbol_info, falling back to rule-based classification."""
    if latex in symbol_info:
        return symbol_info[latex]
    return _fallback_symbol_details(latex)
