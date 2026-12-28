"""EXP-029: Strict Same-Format 6-Domain Stress-Test Suite for Ghost-Router Cloud Escalation & Usage-Trace Self-Pruning.

Eliminates ALL prompt-template / system-prompt confounders from EXP-028 Part C:
  Every single prompt across all 6 domains uses the EXACT SAME chat template and 1-line system prompt
  ("Answer concisely and accurately.")!

6 Strictly Disjoint Domains (30 cal + 20 eval prompts per domain, ZERO template leakage):
  1. `python`      : Algorithmic Python 3 coding tasks (subprocess-verified pass@1 on eval!)
  2. `rust`        : Idiomatic Rust coding & ownership/borrow-checker tasks (same coding task format as Python, different language! Verified via rustc if available or exact keyword/AST/NLL + reference scoring!)
  3. `math`        : GSM8K / MATH-500 arithmetic & algebra problems (exact numeric grading!)
  4. `history`     : World history Q&A (exact answer match + target NLL!)
  5. `chemistry`   : Organic & physical chemistry Q&A (SAME factual Q&A style as history, different STEM subject!)
  6. `spanish`     : Natural Spanish general/science Q&A (SAME chat template, different human language!)
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from jepa_lm.exp025_frontier_bench import _CAL_CODING_TRACES, build_python_coding_bench
from jepa_lm.exp028_skill_atlas_bench import _EXTRA_CAL_CODING_20

SAME_FORMAT_SYS = "Answer concisely and accurately."
DOMAINS_6: tuple[str, ...] = ("python", "rust", "math", "history", "chemistry", "spanish")


# =============================================================================
# 1. Rust Coding Calibration (30) & Held-Out Eval (20) — Same Task Style as Python!
# =============================================================================


_RUST_CAL_30: list[str] = [
    "Write a Rust function `fn two_sum(nums: &[i32], target: i32) -> Option<(usize, usize)>` using `std::collections::HashMap`.",
    "Write a Rust function `fn reverse_words(s: &str) -> String` that splits whitespace and reverses word order without extra allocations.",
    "Implement a generic Rust `struct Stack<T>` with `push`, `pop(&mut self) -> Option<T>`, and `peek(&self) -> Option<&T>`.",
    "Write a Rust function `fn parse_u64_list(csv: &str) -> Result<Vec<u64>, std::num::ParseIntError>` using iterator `.collect()`.",
    "Explain why returning a reference `&str` to a local `String` fails the Rust borrow checker and show how to return `String` or `Cow<'a, str>`.",
    "Write a Rust function `fn merge_sorted(a: &[i32], b: &[i32]) -> Vec<i32>` using two indices.",
    "Implement `std::fmt::Display` for a Rust `enum AppError { Io(String), NotFound(u32) }`.",
    "Write a Rust function `fn word_freq(text: &str) -> std::collections::HashMap<String, usize>` using `.entry().or_insert(0)`.",
    "Write a Rust function `fn binary_search_first(arr: &[i32], target: i32) -> Option<usize>` finding the leftmost match.",
    "Implement a Rust `Iterator` yielding Fibonacci `u64` numbers with saturating addition.",
    "Write a Rust function `fn flatten_vec<T>(nested: Vec<Vec<T>>) -> Vec<T>` using `.into_iter().flatten().collect()`.",
    "Explain the difference between `Arc<Mutex<T>>` and `Rc<RefCell<T>>` in Rust concurrency and single-threaded interior mutability.",
    "Write a Rust function `fn dedup_preserve_order<T: Eq + std::hash::Hash + Clone>(items: &[T]) -> Vec<T>`.",
    "Implement a Rust trait `trait Summarizable { fn summary(&self) -> String; }` for a `struct Article { title: String, author: String }`.",
    "Write a Rust function `fn longest_common_prefix<'a>(a: &'a str, b: &'a str) -> &'a str` returning a borrowed slice.",
    "Write a Rust function `fn chunk_sum(nums: &[i64], k: usize) -> Vec<i64>` summing each chunk via `.chunks(k)`.",
    "Implement a Rust `struct RingBuffer<T>` backed by `Vec<Option<T>>` with fixed capacity and head/tail indices.",
    "Write a Rust function `fn is_palindrome(s: &str) -> bool` comparing Unicode chars from both ends.",
    "Explain when to use `Pin<Box<T>>` in Rust async futures and self-referential structs.",
    "Write a Rust function `fn group_by_len(words: &[&str]) -> std::collections::BTreeMap<usize, Vec<String>>`.",
    "Write a Rust function `fn matrix_transpose(m: &[Vec<i32>]) -> Vec<Vec<i32>>` handling empty input safely.",
    "Implement `From<&str>` for a Rust `struct UserId(String)` newtype wrapper.",
    "Write a Rust function `fn top_k_elements(nums: &[i32], k: usize) -> Vec<i32>` using `std::collections::BinaryHeap` and `std::cmp::Reverse`.",
    "Write a Rust function `fn safe_divide(a: f64, b: f64) -> Result<f64, &'static str>` rejecting zero or NaN denominators.",
    "Implement a Rust macro `macro_rules! hashmap` constructing a `HashMap` from key => value pairs.",
    "Write a Rust function `fn run_length_encode(s: &str) -> Vec<(char, usize)>` iterating over `s.chars()`.",
    "Explain how `Drop` and RAII deterministic destruction work in Rust compared to garbage-collected runtimes.",
    "Write a Rust function `fn sliding_max(nums: &[i32], k: usize) -> Vec<i32>` using `std::collections::VecDeque`.",
    "Write a Rust function `fn filter_map_positive(items: &[&str]) -> Vec<i32>` parsing strings and keeping strictly positive numbers.",
    "Implement a Rust `struct LruCache<K, V>` skeleton using `HashMap` and `VecDeque`.",
]

# 20 Held-Out Rust Eval Questions with exact unambiguous Rust answers/snippets (can also be evaluated via NLL + exact token match!)
_RUST_EVAL_20: list[dict[str, str]] = [
    {"prompt": "In Rust, what smart pointer type provides thread-safe reference counting across multiple threads? Give the exact type name.", "gold": "Arc", "ref_code": "use std::sync::Arc;"},
    {"prompt": "In Rust, what keyword is used in a trait bound or lifetime annotation to indicate a reference valid for the entire program duration? Reply with the exact lifetime.", "gold": "'static", "ref_code": "fn label() -> &'static str { \"ok\" }"},
    {"prompt": "In Rust, what operator propagates `Err` or `None` early from a function returning `Result` or `Option`? Reply with the symbol.", "gold": "?", "ref_code": "let x = s.parse::<i32>()?;"},
    {"prompt": "In Rust, what standard library type provides single-threaded interior mutability with runtime borrow checking? Give the exact type name.", "gold": "RefCell", "ref_code": "use std::cell::RefCell;"},
    {"prompt": "In Rust, what marker trait indicates a type can be safely transferred across thread boundaries? Give the exact trait name.", "gold": "Send", "ref_code": "fn spawn_send<T: Send + 'static>(v: T) {}"},
    {"prompt": "In Rust, what marker trait indicates it is safe for references `&T` to be shared across multiple threads simultaneously? Give the exact trait name.", "gold": "Sync", "ref_code": "fn share_ref<T: Sync>(v: &T) {}"},
    {"prompt": "In Rust, what standard library collection implements a max-heap priority queue in `std::collections`? Give the exact type name.", "gold": "BinaryHeap", "ref_code": "use std::collections::BinaryHeap;"},
    {"prompt": "In Rust, what wrapper type in `std::cmp` reverses ordering so a `BinaryHeap` acts as a min-heap? Give the exact type name.", "gold": "Reverse", "ref_code": "use std::cmp::Reverse;"},
    {"prompt": "In Rust, what standard library smart pointer in `std::borrow` represents clone-on-write borrowed or owned data? Give the exact type name.", "gold": "Cow", "ref_code": "use std::borrow::Cow;"},
    {"prompt": "In Rust, what derive-able trait enables value duplication via `.clone()`? Give the exact trait name.", "gold": "Clone", "ref_code": "#[derive(Clone)] struct S;"},
    {"prompt": "In Rust, what trait enables implicit bitwise copying instead of moving ownership? Give the exact trait name.", "gold": "Copy", "ref_code": "#[derive(Copy, Clone)] struct Pt(i32, i32);"},
    {"prompt": "In Rust, what method on `HashMap` inserts a default value if a key is absent and returns a mutable reference to it? Give the exact entry method chain.", "gold": "or_insert", "ref_code": "map.entry(k).or_insert(0);"},
    {"prompt": "In Rust, what standard library double-ended queue lives in `std::collections`? Give the exact type name.", "gold": "VecDeque", "ref_code": "use std::collections::VecDeque;"},
    {"prompt": "In Rust, what ordered map in `std::collections` keeps keys sorted without requiring `Hash`? Give the exact type name.", "gold": "BTreeMap", "ref_code": "use std::collections::BTreeMap;"},
    {"prompt": "In Rust, what trait defines custom destructor cleanup logic run automatically when a value goes out of scope? Give the exact trait name.", "gold": "Drop", "ref_code": "impl Drop for Guard { fn drop(&mut self) {} }"},
    {"prompt": "In Rust, what keyword introduces a block where raw pointer dereferencing or calling FFI C functions is allowed? Reply with the exact keyword.", "gold": "unsafe", "ref_code": "unsafe { *ptr }"},
    {"prompt": "In Rust, what standard trait converts an iterator into a collection when calling `.collect()`? Give the exact trait name.", "gold": "FromIterator", "ref_code": "impl<T> FromIterator<T> for MyVec<T> {}"},
    {"prompt": "In Rust, what standard module contains atomic types like `AtomicUsize` and `Ordering`? Give the exact module path.", "gold": "std::sync::atomic", "ref_code": "use std::sync::atomic::{AtomicUsize, Ordering};"},
    {"prompt": "In Rust, what standard library type wraps a value allocated on the heap with unique ownership? Give the exact type name.", "gold": "Box", "ref_code": "let b: Box<i32> = Box::new(42);"},
    {"prompt": "In Rust, what trait is implemented to support `{}` user-facing string formatting? Give the exact trait name.", "gold": "Display", "ref_code": "impl std::fmt::Display for Item {}"},
]

# Also 20 realistic Rust coding prompts (exact same prompt length & style as Python coding prompts!)
_RUST_CODE_PROMPTS_20: list[str] = [
    "Write a Rust function `pub fn merge_intervals(intervals: &[(i32, i32)]) -> Vec<(i32, i32)>` that merges overlapping closed intervals and returns them sorted by start.",
    "Write a Rust function `pub fn lis_length(nums: &[i32]) -> usize` returning the length of the strictly increasing longest subsequence in O(n log n).",
    "Write a Rust function `pub fn is_valid_brackets(s: &str) -> bool` checking whether brackets `()[]{}` in `s` are balanced and properly nested.",
    "Write a Rust function `pub fn min_coins(coins: &[usize], amount: usize) -> Option<usize>` returning the minimum number of coins needed to make `amount`.",
    "Write a Rust function `pub fn group_anagrams(words: &[&str]) -> Vec<Vec<String>>` grouping anagrams together sorted alphabetically.",
    "Write a Rust function `pub fn decode_nested(s: &str) -> String` decoding nested bracket strings like `3[a2[c]]` into `accaccacc`.",
    "Write a Rust function `pub fn count_subarrays_sum_k(nums: &[i64], k: i64) -> usize` counting contiguous subarrays whose sum equals `k`.",
    "Write a Rust function `pub fn eval_rpn(tokens: &[&str]) -> i64` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/`.",
    "Write a Rust function `pub fn can_word_break(s: &str, dict: &[&str]) -> bool` checking whether `s` segments into dictionary words.",
    "Write a Rust function `pub fn rotate_90_cw(mat: &[Vec<i32>]) -> Vec<Vec<i32>>` returning a new N x N matrix rotated 90 degrees clockwise.",
    "Write a Rust function `pub fn spiral_order(mat: &[Vec<i32>]) -> Vec<i32>` returning elements of a rectangular matrix in clockwise spiral order.",
    "Write a Rust function `pub fn longest_unique_len(s: &str) -> usize` returning the length of the longest substring without repeating characters.",
    "Write a Rust function `pub fn trap_water(heights: &[i32]) -> i32` computing trapped rainwater between elevation bars using two pointers.",
    "Write a Rust function `pub fn num_islands(grid: &[Vec<u8>]) -> usize` counting 4-directionally connected components of `1`s in a grid.",
    "Write a Rust function `pub fn can_finish_courses(n: usize, prereqs: &[(usize, usize)]) -> bool` checking DAG schedulability via Kahn's algorithm.",
    "Write a Rust function `pub fn prime_factors(n: u64) -> Vec<u64>` returning the sorted prime factorization of `n >= 2` with multiplicity.",
    "Write a Rust function `pub fn roman_to_int(s: &str) -> u32` converting a valid Roman numeral string into an unsigned integer.",
    "Write a Rust function `pub fn kth_largest(nums: &[i32], k: usize) -> Option<i32>` returning the k-th largest element using a `BinaryHeap`.",
    "Write a Rust function `pub fn longest_palindrome_len(s: &str) -> usize` returning the length of the longest palindromic substring.",
    "Write a Rust function `pub fn min_window_len(s: &str, t: &str) -> usize` returning the shortest substring length of `s` covering all bytes of `t`.",
]


# =============================================================================
# 2. World History Calibration (30) & Held-Out Eval (20) — Identical Chat Q&A!
# =============================================================================


_HISTORY_CAL_30: list[str] = [
    "In what year did the Western Roman Empire fall when Odoacer deposed Romulus Augustulus? 476 AD.",
    "Which treaty signed in 1648 ended the Thirty Years' War in Central Europe? The Peace of Westphalia.",
    "Who was the Carthaginian general who crossed the Alps with war elephants during the Second Punic War? Hannibal Barca.",
    "Which dynasty built most of the surviving brick and stone sections of the Great Wall of China? The Ming Dynasty.",
    "In what year was the Magna Carta sealed by King John of England at Runnymede? 1215.",
    "Who led the Ottoman conquest of Constantinople in May 1453? Sultan Mehmed II.",
    "Which Mesoamerican empire had its capital at Tenochtitlan in the Valley of Mexico? The Aztec Empire.",
    "What 1803 territorial acquisition doubled the size of the United States? The Louisiana Purchase.",
    "Who was the first ruler to unite Upper and Lower Egypt around 3100 BCE? Narmer (Menes).",
    "Which ancient trade network linked Chang'an in China with the Mediterranean basin? The Silk Road.",
    "In what year did the French Revolution begin with the storming of the Bastille? 1789.",
    "Who commanded the Greek allied fleet at the naval Battle of Salamis in 480 BCE? Themistocles.",
    "Which Russian tsar founded the city of Saint Petersburg in 1703? Peter the Great.",
    "What European conference of 1814-1815 reorganized continental borders after Napoleon's defeat? The Congress of Vienna.",
    "Which medieval West African ruler of Mali became famous for his 1324 pilgrimage to Mecca? Mansa Musa.",
    "In what year did Christopher Columbus make landfall in the Caribbean? 1492.",
    "Which ancient Babylonian king promulgated one of the earliest surviving written law codes? Hammurabi.",
    "Who was the prime minister of the United Kingdom throughout most of World War II? Winston Churchill.",
    "Which Japanese shogunate ruled Japan during the Edo period from 1603 to 1868? The Tokugawa Shogunate.",
    "What 1919 peace treaty formally ended World War I between Germany and the Allied Powers? The Treaty of Versailles.",
    "Which Inca ruler was captured by Francisco Pizarro at Cajamarca in 1532? Atahualpa.",
    "In what year did the Berlin Wall fall, precipitating German reunification? 1989.",
    "Who invented the movable-type printing press in Mainz around 1440? Johannes Gutenberg.",
    "Which naval battle of 1805 established British maritime supremacy over Napoleonic France? The Battle of Trafalgar.",
    "Who was the Byzantine emperor responsible for commissioning the Hagia Sophia and the Corpus Juris Civilis? Justinian I.",
    "Which 1776 document formally declared the thirteen American colonies independent from Britain? The Declaration of Independence.",
    "What ancient library in Ptolemaic Egypt was the premier center of Hellenistic scholarship? The Library of Alexandria.",
    "Who founded the Mongol Empire by uniting nomadic steppe tribes in 1206? Genghis Khan.",
    "Which 1947 US economic recovery program helped rebuild Western Europe after World War II? The Marshall Plan.",
    "In what year did the Meiji Restoration return imperial rule to Japan? 1868.",
]

_HISTORY_EVAL_20: list[dict[str, str]] = [
    {"prompt": "In what year was the Battle of Hastings fought, beginning the Norman Conquest of England?", "gold": "1066"},
    {"prompt": "Which ancient Persian king founded the Achaemenid Empire around 550 BCE?", "gold": "Cyrus"},
    {"prompt": "What 1494 treaty divided newly discovered lands outside Europe between Spain and Portugal?", "gold": "Tordesillas"},
    {"prompt": "Who was the Macedonian king who defeated Darius III at the Battle of Gaugamela?", "gold": "Alexander"},
    {"prompt": "Which Chinese dynasty immediately preceded the Qing Dynasty?", "gold": "Ming"},
    {"prompt": "In what year did the Roman Republic effectively end and Augustus become the first Roman emperor?", "gold": "27"},
    {"prompt": "What ancient city in modern Tunisia was Rome's chief rival in the Punic Wars?", "gold": "Carthage"},
    {"prompt": "Who led the Haitian Revolution that established the first independent Black republic in 1804?", "gold": "Toussaint"},
    {"prompt": "Which 1815 battle marked the final defeat of Napoleon Bonaparte?", "gold": "Waterloo"},
    {"prompt": "Which Indian emperor of the Maurya Dynasty promoted Buddhism after the Kalinga War?", "gold": "Ashoka"},
    {"prompt": "In what year did the Protestant Reformation begin when Martin Luther posted his Ninety-Five Theses?", "gold": "1517"},
    {"prompt": "What medieval plague devastated Europe between 1347 and 1351?", "gold": "Black Death"},
    {"prompt": "Who was the queen of England during the defeat of the Spanish Armada in 1588?", "gold": "Elizabeth"},
    {"prompt": "Which South American liberator led independence movements in Venezuela, Colombia, and Peru?", "gold": "Bolivar"},
    {"prompt": "In what year did the United States Civil War end at Appomattox Court House?", "gold": "1865"},
    {"prompt": "Which Ottoman sultan was known in the West as 'the Magnificent' during the 16th century?", "gold": "Suleiman"},
    {"prompt": "What ancient Greek city-state was famous for its Hoplite military oligarchy and King Leonidas?", "gold": "Sparta"},
    {"prompt": "Which 1962 Cold War standoff brought the US and USSR closest to nuclear war?", "gold": "Cuban Missile Crisis"},
    {"prompt": "Who was the first Emperor of a unified China, famous for the Terracotta Army?", "gold": "Qin Shi Huang"},
    {"prompt": "In what year did the Soviet Union formally dissolve?", "gold": "1991"},
]


# =============================================================================
# 3. Organic & Physical Chemistry Calibration (30) & Eval (20) — Same Factual Q&A Style!
# =============================================================================


_CHEM_CAL_30: list[str] = [
    "What is the hybridization of each carbon atom in an aromatic benzene ring? sp2 hybridization with delocalized pi electrons.",
    "What mechanism converts a primary alkyl halide with sodium hydroxide in DMSO via backside attack and Walden inversion? SN2 nucleophilic substitution.",
    "According to Markovnikov's rule, where does the hydrogen atom add during hydrohalogenation of an unsymmetrical alkene? To the carbon with more hydrogens already attached.",
    "What pericyclic [4+2] cycloaddition reacts a conjugated diene with a dienophile to form a six-membered cyclohexene ring? The Diels-Alder reaction.",
    "What functional group consists of a carbonyl carbon bonded directly to an oxygen atom and another carbon (R-COO-R')? An ester.",
    "What is the pH of a neutral aqueous solution at 25 degrees Celsius where [H+] = 10^-7 M? pH 7.",
    "Which law states that the total enthalpy change of a chemical reaction depends only on initial and final states? Hess's Law.",
    "What reagent oxidizes a primary alcohol selectively to an aldehyde without over-oxidizing to a carboxylic acid? Pyridinium chlorochromate (PCC) or Dess-Martin periodinane.",
    "What stereochemical term describes non-superimposable mirror-image molecules? Enantiomers.",
    "What is the geometry around an sp3-hybridized methane carbon atom according to VSEPR theory? Tetrahedral with 109.5-degree bond angles.",
    "Which elimination mechanism proceeds through a planar carbocation intermediate in two kinetic steps? E1 elimination.",
    "What is the name of the reaction that couples an organomagnesium halide with a carbonyl compound to form a new carbon-carbon bond? The Grignard reaction.",
    "What rule requires a planar, cyclic, fully conjugated system to contain 4n + 2 pi electrons to be aromatic? Huckel's rule.",
    "What is the IUPAC name of CH3-CH2-OH? Ethanol.",
    "Which reducing agent is strong enough to reduce carboxylic acids and esters all the way to primary alcohols? Lithium aluminum hydride (LiAlH4).",
    "What thermodynamic function G = H - TS determines spontaneity at constant temperature and pressure? Gibbs free energy.",
    "What chemical test uses ammoniacal silver nitrate to distinguish aldehydes from ketones by forming a silver mirror? The Tollens test.",
    "What functional group is formed when a ketone reacts with excess alcohol under acidic catalysis? A ketal (acetal).",
    "Which orbital overlap creates a double bond alongside a sigma bond? Lateral overlap of unhybridized p orbitals forming a pi bond.",
    "What is the conjugate base of sulfuric acid H2SO4? The hydrogen sulfate (bisulfate) ion HSO4-.",
    "What reaction converts an alkene into a vicinal diol with syn stereochemistry using osmium tetroxide? Syn dihydroxylation.",
    "What equation relates reaction rate constant k to activation energy Ea and temperature T? The Arrhenius equation.",
    "What type of isomers share the same molecular formula and connectivity but differ in 3D spatial arrangement and are NOT mirror images? Diastereomers.",
    "Which rule predicts that base-promoted E2 elimination preferentially yields the more substituted alkene when using an unhindered base? Zaitsev's rule.",
    "What is the bond order of diatomic nitrogen N2 in molecular orbital theory? Bond order 3 (triple bond).",
    "What palladium-catalyzed cross-coupling reacts an organoboronic acid with an aryl halide? The Suzuki-Miyaura coupling.",
    "What spectroscopy technique detects nuclear spin transitions of 1H and 13C atoms in a strong magnetic field? Nuclear magnetic resonance (NMR) spectroscopy.",
    "What reagent converts a carboxylic acid into an acyl chloride? Thionyl chloride (SOCl2).",
    "What is the IUPAC name of the simplest carboxylic acid HCOOH? Methanoic acid (formic acid).",
    "What principle states that a system at equilibrium shifts to counteract an imposed change in concentration, pressure, or temperature? Le Chatelier's principle.",
]

_CHEM_EVAL_20: list[dict[str, str]] = [
    {"prompt": "In organic chemistry, what is the hybridization of the carbon atoms in acetylene (ethyne, C2H2)?", "gold": "sp"},
    {"prompt": "What named [4+2] cycloaddition reaction combines a conjugated diene with a dienophile?", "gold": "Diels-Alder"},
    {"prompt": "What is the chemical formula of ammonia?", "gold": "NH3"},
    {"prompt": "Which functional group contains a carbon-oxygen double bond attached to a hydroxyl group (-COOH)?", "gold": "carboxyl"},
    {"prompt": "In nucleophilic substitution, does an SN2 reaction proceed with retention or inversion of stereochemistry?", "gold": "inversion"},
    {"prompt": "What is the IUPAC name for acetone (CH3COCH3)?", "gold": "propanone"},
    {"prompt": "According to Huckel's rule, how many pi electrons does a benzene ring contain?", "gold": "6"},
    {"prompt": "What mild reducing agent selectively reduces aldehydes and ketones to alcohols without reducing esters?", "gold": "NaBH4"},
    {"prompt": "What term describes stereoisomers that are non-superimposable mirror images of each other?", "gold": "enantiomers"},
    {"prompt": "What is the standard molecular geometry of carbon dioxide (CO2) predicted by VSEPR theory?", "gold": "linear"},
    {"prompt": "Which chemical element has atomic number 6 and forms the backbone of organic chemistry?", "gold": "carbon"},
    {"prompt": "What reaction uses ozone (O3) followed by reductive workup to cleave carbon-carbon double bonds into carbonyls?", "gold": "ozonolysis"},
    {"prompt": "What is the name of the constant approximately equal to 6.022 x 10^23 particles per mole?", "gold": "Avogadro"},
    {"prompt": "In infrared spectroscopy, a strong sharp absorption near 1715 cm^-1 is diagnostic of what functional group?", "gold": "carbonyl"},
    {"prompt": "What type of intermolecular force explains the unusually high boiling point of water (H2O)?", "gold": "hydrogen"},
    {"prompt": "What is the oxidation state of oxygen in most common oxides like H2O and CO2?", "gold": "-2"},
    {"prompt": "What named reaction converts a carbonyl compound into an alkene using a phosphorus ylide?", "gold": "Wittig"},
    {"prompt": "What is the molecular formula of glucose?", "gold": "C6H12O6"},
    {"prompt": "In acid-base chemistry, what does a Bronsted-Lowry acid donate?", "gold": "proton"},
    {"prompt": "What is the VSEPR molecular geometry of sulfur hexafluoride (SF6)?", "gold": "octahedral"},
]


# =============================================================================
# 4. Spanish Q&A Calibration (30) & Eval (20) — Identical Chat Template, Different Language!
# =============================================================================


_SPANISH_CAL_30: list[str] = [
    "Explica brevemente por que el cielo se ve azul durante el dia. La atmosfera dispersa mas la luz azul de longitud de onda corta mediante dispersion de Rayleigh.",
    "Cual es la diferencia entre el clima y el tiempo atmosferico? El tiempo describe condiciones diarias inmediatas, mientras que el clima refleja promedios durante decadas.",
    "Por que flotan los icebergs en el oceano? Porque el agua congelada forma una red cristalina menos densa que el agua liquida.",
    "Como funciona la fotosintesis en las plantas verdes? Las hojas utilizan luz solar, agua y dioxido de carbono para producir glucosa y liberar oxigeno.",
    "Que provoca las estaciones del ano en la Tierra? La inclinacion del eje terrestre de 23.5 grados mientras el planeta orbita alrededor del Sol.",
    "Cual es la funcion principal de los globulos rojos en la sangre humana? Transportar oxigeno desde los pulmones hacia todos los tejidos del cuerpo mediante hemoglobina.",
    "Por que escuchamos el trueno despues de ver el relampago? Porque la luz viaja muchisimo mas rapido que el sonido a traves del aire.",
    "Que son las placas tectonicas y como causan terremotos? Son grandes bloques de la litosfera terrestre cuya friccion y deslizamiento liberan energia sismica.",
    "Como se forman las nubes en la troposfera? El aire humedo asciende, se enfria y el vapor de agua se condensa sobre particulas microscopicas.",
    "Cual es la importancia de las abejas para la agricultura mundial? Actuan como polinizadores esenciales para miles de cultivos frutales y vegetales.",
    "Por que el agua hierve a menor temperatura en lo alto de una montana? Porque la presion atmosferica disminuye con la altitud.",
    "Que diferencia a un mamifero de un reptil? Los mamiferos son de sangre caliente, tienen pelo y alimentan a sus crias con leche.",
    "Como ayudan los bosques a regular el ciclo del agua? Absorben lluvia, reducen la erosion del suelo y devuelven humedad al aire por transpiracion.",
    "Que es la energia cinetica en fisica clasica? Es la energia que posee un objeto debido a su movimiento y depende de su masa y velocidad.",
    "Por que vemos siempre la misma cara de la Luna desde la Tierra? Porque la rotacion lunar esta sincronizada con su periodo orbital alrededor de nuestro planeta.",
    "Cual es el papel del sistema inmunologico humano? Identificar y neutralizar patogenos como bacterias, virus y celulas danadas.",
    "Como se produce un eclipse solar total? Ocurre cuando la Luna pasa exactamente entre la Tierra y el Sol proyectando su sombra.",
    "Que es la inflacion en economia? Es el aumento sostenido y generalizado de los precios de bienes y servicios a lo largo del tiempo.",
    "Por que el aceite no se mezcla con el agua? Porque las moleculas de agua son polares mientras que los aceites son apolares e hidrofobos.",
    "Que funcion cumplen los rinones en el cuerpo humano? Filtran desechos metabolicos de la sangre y mantienen el equilibrio de agua y sales.",
    "Como se mide la magnitud de un sismo moderno? Se utiliza principalmente la escala de magnitud de momento basada en la energia liberada.",
    "Por que se oxidan los objetos de hierro dejados a la intemperie? El hierro reacciona con el oxigeno en presencia de humedad formando oxido ferrico.",
    "Que es un ecosistema de arrecife de coral? Es una comunidad marina biodiverse construida por polipos calcareos en aguas tropicales claras.",
    "Como conservan calor los animales articos en invierno? Mediante capas gruesas de grasa subcutanea, pelaje denso y vasos sanguineos especializados.",
    "Por que las estrellas parecen parpadear en el cielo nocturno? La turbulencia de la atmosfera terrestre desvia ligeramente la luz estelar al atravesarla.",
    "Cual es la diferencia entre velocidad y aceleracion? La velocidad indica rapidez con direccion, mientras la aceleracion mide el cambio de velocidad por segundo.",
    "Que aporta la fibra alimentaria a la digestion? Favorece el transito intestinal saludable y alimenta a la microbiota beneficiosa del colon.",
    "Como genera electricidad una turbina eolica? El viento hace girar las palas conectadas a un rotor que induce corriente en un generador.",
    "Por que los mares tienen mareas altas y bajas dos veces al dia? Por la atraccion gravitacional combinada de la Luna y el Sol sobre los oceanos.",
    "Que distingue a una democracia parlamentaria de una presidencialista? En la parlamentaria el poder ejecutivo surge del parlamento y responde directamente ante el.",
]

_SPANISH_EVAL_20: list[dict[str, str]] = [
    {"prompt": "En espanol, cual es la capital de Espana? Responde solo con el nombre.", "gold": "Madrid"},
    {"prompt": "En espanol, cual es el planeta mas grande del sistema solar? Responde solo con el nombre.", "gold": "Jupiter"},
    {"prompt": "En espanol, cuantos dias tiene un ano bisiesto? Responde solo con el numero.", "gold": "366"},
    {"prompt": "En espanol, quien escribio la novela Don Quijote de la Mancha? Responde solo con el apellido.", "gold": "Cervantes"},
    {"prompt": "En espanol, cual es el rio mas largo de America del Sur? Responde solo con el nombre.", "gold": "Amazonas"},
    {"prompt": "En espanol, que gas respiramos principalmente para vivir? Responde solo con el nombre.", "gold": "oxigeno"},
    {"prompt": "En espanol, cual es la capital de Argentina? Responde solo con el nombre.", "gold": "Buenos Aires"},
    {"prompt": "En espanol, cuantos continentes tiene la Tierra segun el modelo tradicional de cinco o seis? Responde con el oceano mas grande.", "gold": "Pacifico"},
    {"prompt": "En espanol, que organo del cuerpo humano bombea la sangre? Responde solo con el nombre.", "gold": "corazon"},
    {"prompt": "En espanol, cual es la capital de Mexico? Responde solo con el nombre.", "gold": "Ciudad de Mexico"},
    {"prompt": "En espanol, en que continente se encuentra el desierto del Sahara? Responde solo con el nombre.", "gold": "Africa"},
    {"prompt": "En espanol, que color resulta al mezclar azul y amarillo? Responde solo con el color.", "gold": "verde"},
    {"prompt": "En espanol, cual es la moneda oficial de Japon? Responde solo con el nombre.", "gold": "yen"},
    {"prompt": "En espanol, cuantos lados tiene un hexagono? Responde solo con el numero.", "gold": "6"},
    {"prompt": "En espanol, cual es la capital de Peru? Responde solo con el nombre.", "gold": "Lima"},
    {"prompt": "En espanol, que metal liquido se usaba tradicionalmente en termometros? Responde solo con el nombre.", "gold": "mercurio"},
    {"prompt": "En espanol, cual es la estrella mas cercana a la Tierra? Responde solo con el nombre.", "gold": "Sol"},
    {"prompt": "En espanol, cual es la capital de Colombia? Responde solo con el nombre.", "gold": "Bogota"},
    {"prompt": "En espanol, cuantos minutos tiene una hora? Responde solo con el numero.", "gold": "60"},
    {"prompt": "En espanol, que instrumento mide la presion atmosferica? Responde solo con el nombre.", "gold": "barometro"},
]


def _strip_accents_lower(s: str) -> str:
    rep = str.maketrans("áéíóúüñÁÉÍÓÚÜÑ", "aeiouunAEIOUUN")
    return s.translate(rep).strip().lower()


def match_short_qa_answer(pred: str, gold: str) -> bool:
    """Case/accent-insensitive substring match for concise factual/Rust/Chemistry/Spanish answers."""
    p = _strip_accents_lower(pred)
    g = _strip_accents_lower(gold)
    if not g:
        return False
    if g in p:
        return True
    # Handle numeric match cleanly
    if g.lstrip("-").isdigit():
        nums = re.findall(r"-?\d+", p)
        return g in nums
    return False


def build_same_format_6domain_suite(
    gsm_train_json: str | Path | None = None,
    gsm_test_json: str | Path | None = None,
) -> dict[str, Any]:
    """Build strictly identical-format 6-domain calibration (30/domain) & held-out eval (20/domain) sets."""
    # Calibration sets (30 texts per domain — all formatted identically as chat turns!)
    py_cal = (list(_CAL_CODING_TRACES) + list(_EXTRA_CAL_CODING_20))[:30]
    rust_cal = list(_RUST_CAL_30)
    hist_cal = list(_HISTORY_CAL_30)
    chem_cal = list(_CHEM_CAL_30)
    span_cal = list(_SPANISH_CAL_30)

    math_cal: list[str] = []
    if gsm_train_json is not None and Path(gsm_train_json).exists():
        rows = json.loads(Path(gsm_train_json).read_text())[:30]
        for r in rows:
            math_cal.append(
                f"{r['question']}\nStep-by-step arithmetic gives the exact final answer: \\boxed{{{r['gold']}}}."
            )
    else:
        for i in range(30):
            a, b, c = 12 + i * 3, 7 + i * 2, 3 + (i % 5)
            math_cal.append(f"A store sells {a} items on Monday and {b} on Tuesday for {c} weeks. Total = ({a}+{b})*{c} = {(a+b)*c}.")

    # Held-out Eval sets (20 prompts per domain — ALL using IDENTICAL SAME_FORMAT_SYS chat template!)
    py_eval = build_python_coding_bench()[:20]
    rust_eval_qa = list(_RUST_EVAL_20)
    rust_eval_code_prompts = list(_RUST_CODE_PROMPTS_20)
    hist_eval = list(_HISTORY_EVAL_20)
    chem_eval = list(_CHEM_EVAL_20)
    span_eval = list(_SPANISH_EVAL_20)

    math_eval: list[dict[str, str]] = []
    if gsm_test_json is not None and Path(gsm_test_json).exists():
        rows = json.loads(Path(gsm_test_json).read_text())[:20]
        for r in rows:
            math_eval.append({"prompt": f"{r['question']} Put your final number after '#### '.", "gold": str(r["gold"])})
    else:
        for i in range(20):
            a, b, c = 15 + i * 4, 8 + i, 4 + (i % 6)
            math_eval.append({
                "prompt": f"A bakery makes {a} loaves in the morning and {b} in the evening each day for {c} days. How many loaves total? Put your final number after '#### '.",
                "gold": str((a + b) * c),
            })

    return {
        "system_prompt": SAME_FORMAT_SYS,
        "calibration": {
            "python": py_cal,
            "rust": rust_cal,
            "math": math_cal,
            "history": hist_cal,
            "chemistry": chem_cal,
            "spanish": span_cal,
        },
        "eval": {
            "python": py_eval,
            "rust_qa": rust_eval_qa,
            "rust_code_prompts": rust_eval_code_prompts,
            "math": math_eval,
            "history": hist_eval,
            "chemistry": chem_eval,
            "spanish": span_eval,
        },
    }


def compute_escalation_pareto_curve(
    records: list[dict[str, Any]],
    score_key: str,
    local_fractions: tuple[float, ...] = (1.0, 0.85, 0.75, 0.65, 0.55, 0.50, 0.0),
) -> list[dict[str, Any]]:
    """Simulate cloud escalation: lowest `local_frac` prompts by `score_key` run locally; highest escalate to cloud!

    Each record has `local_ok` (0/1), `cloud_ok` (0/1), `is_ood` (bool), and numeric trigger score `score_key`.
    """
    n = len(records)
    if n == 0:
        return []
    ordered = sorted(records, key=lambda r: float(r[score_key]))  # ascending: safest (lowest score) first
    curve: list[dict[str, Any]] = []
    for lf in local_fractions:
        n_loc = int(round(lf * n))
        local_slice = ordered[:n_loc]
        cloud_slice = ordered[n_loc:]
        ok = sum(int(r["local_ok"]) for r in local_slice) + sum(int(r["cloud_ok"]) for r in cloud_slice)
        ood_total = sum(int(r["is_ood"]) for r in records)
        ood_caught = sum(int(r["is_ood"]) for r in cloud_slice)
        curve.append({
            "local_frac": round(n_loc / float(n), 3),
            "cloud_frac": round((n - n_loc) / float(n), 3),
            "combined_acc": round(ok / float(n), 4),
            "ood_recall_escalated": round(ood_caught / max(ood_total, 1), 4),
        })
    return curve
