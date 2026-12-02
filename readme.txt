================================================================================
REPRODUCING "ON THE NATURE OF CAVITIES ON PROTEIN SURFACES"
Nayal M. & Honig B., Proteins 63:892-906 (2006)

Josh Duran -- CSE 407 Structural Bioinformatics -- Final Project
================================================================================

CONTENTS OF THIS FILE
  1. What the paper claims, and what this repository shows
  2. How to run everything
  3. The repository layout
  4. Every script: what it does, how to run it, what it writes
  5. Every output file: what it is and how to read it
  6. Why these outputs reproduce the paper
  7. Where this implementation departs from the paper, and why
  8. The CSE 407 extension: a modern data set
  9. Known limitations


================================================================================
1. WHAT THE PAPER CLAIMS, AND WHAT THIS REPOSITORY SHOWS
================================================================================

The paper asks two questions.

  (a) Can computed properties of a surface cavity identify which cavity on a
      protein binds a drug, more accurately than the obvious rule of thumb
      "the drug binds in the largest pocket"?

  (b) Which properties actually matter?

The paper's answers: yes, clearly -- a Random Forest reaches a balanced error
rate of 7.2% against 15.7% for the largest-cavity rule -- and the properties
that matter are almost entirely those of size and shape, even though the
classifier was trained on chemistry as well.

This repository reproduces both answers from scratch, using different surface
software, different atomic radii, a substituted electrostatics model and about
a third as many attributes. The headline comparison, from outputs/results.txt:

                                   this work        paper
    Random Forest, balanced error       6.1%         7.2%
    Random Forest, coverage            89.9%        88.9%
    Matthews correlation                0.73         0.77
    area under the ROC curve            0.98         0.97
    largest-cavity baseline, BER       20.8%        15.7%
    size and shape attributes only      7.6%         7.4%

Both of the paper's conclusions hold. The forest beats the largest-cavity rule
by a wide margin, and a model restricted to size and shape performs essentially
as well as one given every attribute.

Section 6 argues in detail why this constitutes a reproduction. Section 7 lists
every place where this implementation differs from the original.


================================================================================
2. HOW TO RUN EVERYTHING
================================================================================

  Step 1 -- create the environment (once):

      conda env create -f environment.yml
      conda activate screen

  This installs Python 3.11, numpy, scipy, scikit-learn, pandas, matplotlib,
  joblib, requests, rdkit, and MSMS. MSMS is the surface-construction program
  and nothing runs without it.

  Step 2 -- run the project:

      python runProject.py

  Run it from the repository root, the folder containing code/ and data/. It
  takes no arguments. It creates outputs/ if absent and fills it; outputs/ may
  be deleted first and will be regenerated without error.

  The run takes roughly 90 minutes. Progress is printed as it goes. Stages that
  already have their output are skipped, so an interrupted run can be restarted
  with the same command. Large intermediate files (molecular surfaces, about
  1.1 GB for Set A) go into work/, which is not part of the repository; delete
  work/ as well to force a complete rebuild from the structures in data/.

  Internet access is needed only if data/ does not already contain the
  structures. It does, so the reproduction runs offline. The Set B extension
  re-queries the PDB only if data/set_b/ is empty.

  Expected final lines:

      ======================================================================
      DONE in 88 minutes. Everything is in outputs/
      ======================================================================


================================================================================
3. THE REPOSITORY LAYOUT
================================================================================

  runProject.py                  runs the whole analysis, no arguments
  readme.txt                     this file
  environment.yml                the conda environment
  CSE407-Duran-finalPresentation.pdf    the final presentation slides
  OriginalPaper.pdf              Nayal & Honig (2006), the paper reproduced

  code/                          every script, in pipeline order
      build_set_a.py
      make_surfaces.py
      find_cavities.py
      compute_features.py
      train_evaluate.py
      build_set_b.py
      predict_set_b.py
      make_comparison.py

  data/                          every input
      set_a_perola_table1.csv    Perola et al. (2004) Table I, transcribed
      set_a/pdb/                 the 99 structures (99 .pdb files)
      set_a/ligands/             the drug extracted from each, one file each
      set_b/                     the modern extension set, same layout
      set_b/set_b_summary.csv    what was selected and why
      set_b/query.json           the exact PDB search used, and its date

  outputs/                       EMPTY in the repository. runProject.py fills it.
  reference_outputs/             the same files, already computed, so the results
                                 can be read without waiting for a 90-minute run.
                                 Nothing in the pipeline reads this folder; it is
                                 there for convenience only, and running
                                 runProject.py reproduces every file in it.
  work/                          large intermediates; regenerated, not committed


================================================================================
4. EVERY SCRIPT: WHAT IT DOES, HOW TO RUN IT, WHAT IT WRITES
================================================================================

runProject.py normally calls all of these in order. Each is also runnable on
its own; the example command lines below are exactly what runProject.py issues.
Every script responds to --help.

--------------------------------------------------------------------------------
code/build_set_a.py -- assemble the paper's data set
--------------------------------------------------------------------------------
ROLE
  Turns the list of PDB codes in Perola et al.'s Table I into downloaded
  structures, and works out which molecule in each file is the drug.

  The paper uses the 100 protein-drug complexes assembled by Perola, Walters &
  Charifson (2004) to benchmark docking programs. One code, 1ly7, now points to
  an unrelated structure and is dropped, leaving 99 -- the same 99 the paper used.

  Table I lists each ligand's heavy-atom count but not its three-letter PDB
  chemical-component code. This script therefore identifies the drug by counting
  the non-hydrogen atoms of every non-water HETATM group in the file and taking
  the group whose count matches Perola's. Hydrogens are excluded because X-ray
  structures generally do not resolve them and Perola's count excludes them too.

EXAMPLE
  python code/build_set_a.py --table data/set_a_perola_table1.csv --out work/set_a

WRITES
  work/set_a/pdb/<id>.pdb                the downloaded structure
  work/set_a/ligands/<id>_ligand.pdb     just the drug's atoms
  work/set_a/set_a_summary.csv           one row per entry: which molecule was
                                         chosen, its atom count against Perola's,
                                         the difference, and a status

RESULT OBTAINED
  99 of 99 structures resolved: 96 exact heavy-atom matches, 1 off by a single
  atom (1atl, 23 vs 22), and 2 dipeptide ligands stored as two separate residues
  (3cpa glycyl-tyrosine, 3tmn valyl-tryptophan) matched as residue pairs. The
  status column in set_a_summary.csv records this for every entry.

--------------------------------------------------------------------------------
code/make_surfaces.py -- build the two surfaces
--------------------------------------------------------------------------------
ROLE
  SCREEN defines cavity depth by comparing two surfaces of the same protein.
  This script cleans each structure and builds both with MSMS.

  Cleaning keeps protein ATOM records only. Waters, the drug, metal ions and
  crystallisation additives are all removed, because anything left sitting in a
  pocket fills it and the surface would pass straight over the very cavity we
  are trying to find. The drug's coordinates are kept separately (written by
  build_set_a.py) for labelling later. Hydrogens are dropped, only the first
  model is read, and one alternate location is kept per atom.

  Each atom becomes a sphere with its Bondi van der Waals radius (C 1.70,
  N 1.55, O 1.52, S 1.80 A). MSMS then runs twice on the same atoms:

    probe 1.4 A -- the radius of a water molecule. This traces the MOLECULAR
                   SURFACE, which follows every crevice a water can enter.
    probe 5.0 A -- about the size of a small drug. Too large to enter pockets,
                   so it bridges over them. This is the ENVELOPE SURFACE, and
                   it acts as "sea level" against which depth is measured.

EXAMPLE
  python code/make_surfaces.py --set-a work/set_a

WRITES
  work/set_a/surfaces/<id>/<id>.xyzr        atoms as x y z radius (MSMS input)
  work/set_a/surfaces/<id>/<id>_atoms.tsv   the same atoms with residue and atom
                                            names, in the same order -- this is
                                            how a surface vertex is later traced
                                            back to the atom beneath it
  work/set_a/surfaces/<id>/<id>_ms.vert/.face    molecular surface mesh
  work/set_a/surfaces/<id>/<id>_env.vert/.face   envelope surface mesh
  work/set_a/surfaces_summary.csv           vertex and face counts per protein

RESULT OBTAINED
  99 of 99 proteins succeeded, no failures, 1.1 GB of mesh. The molecular
  surface has more vertices than the envelope for every single protein, which is
  the expected relationship: the small probe resolves detail the large one
  skims over.

--------------------------------------------------------------------------------
code/find_cavities.py -- depth, the cutoff, and cavity detection
--------------------------------------------------------------------------------
ROLE
  Turns the two meshes into a list of cavities with labels. Four steps, which
  are the core of the SCREEN algorithm:

  1. DEPTH. For each vertex of the molecular surface, the shortest distance to
     the envelope surface. Implemented as the distance to the nearest envelope
     vertex, found with a k-d tree (scipy.spatial.cKDTree). Depth is zero on
     exposed convex bumps, where the two surfaces coincide, and large inside
     pockets, where only the small probe could reach.

  2. CUTOFF. A vertex is "deep" if its depth exceeds 2.0 A. The paper chose this
     by visual inspection and reports that cavity detection is insensitive
     anywhere from 1.5 to 2.5 A, with only cavity sizes shifting. Exposed as
     --cutoff.

  3. GROUPING. Deep vertices connected to one another by triangle edges form one
     cavity -- single-link clustering over the surface triangulation, which is a
     flood fill over the mesh. The paper chose single-link precisely because it
     assumes nothing about a cavity's size or shape.

  4. CONTRACTION AND EXPANSION. Single-link clustering has one known failure: a
     chain of deep vertices one vertex wide can wrongly merge two genuinely
     separate pockets into a single meaningless cavity. Contraction removes
     every deep vertex that touches a non-deep vertex; a one-vertex-wide chain
     is entirely boundary, so it disappears and the false link is cut. The
     groups are then recomputed, and expansion returns each removed vertex to
     the surviving cavity it touches, restoring the rims that real pockets lost.
     A vertex touching two cavities joins the larger -- the paper does not
     specify a tie-break, so this one is stated here.

  The script then measures each cavity (area, depth statistics, lining atoms and
  residues), ranks them by floor surface area, and assigns preliminary labels: a
  cavity is in contact with the drug if one of its lining atoms lies within
  4.0 A of a drug atom, and the PRIMARY drug-binding cavity is the one with the
  largest fraction of its surface in contact. Any other cavity the drug touches
  is SECONDARY.

  --min-area discards cavities below a floor area. This is an addition, not in
  the paper; section 7 explains why it is needed and what it does.

EXAMPLE
  python code/find_cavities.py --set-a work/set_a --min-area 10

WRITES
  work/set_a/surfaces/<id>/<id>_cavities.npz   per-vertex depth, deep flag and
                                               cavity rank, for every vertex
  work/set_a/cavities.csv                      one row per cavity: rank, area,
                                               mean and max depth, atom and
                                               residue counts, contact fraction,
                                               label
  work/set_a/cavity_summary.csv                one row per protein

RESULT OBTAINED
  2,885 cavities across the 99 proteins (29.1 per protein; the paper reports
  1,347 and 13.6). 64 secondary cavities (paper: 61). The drug touches at least
  one detected cavity in 99 of 99 proteins, exactly as in the paper -- cavity
  detection never misses the real binding site.

--------------------------------------------------------------------------------
code/compute_features.py -- describe every cavity
--------------------------------------------------------------------------------
ROLE
  Computes the attribute profile of each cavity: 156 attributes spanning the
  paper's eight categories (size, shape, electrostatics, hydrophobicity,
  hydrogen bonding, amino acid composition, secondary structure, rigidity).

  The underlying idea is one mapping repeated: MSMS records, for every surface
  vertex, which protein atom lies beneath it. So any chemical property of an
  atom can be painted onto the surface above it, and any cavity can then be
  summarised by the statistics of its vertices -- average, standard deviation,
  minimum, maximum, entropy and histogram bins. That repetition is how the paper
  reaches 408 attributes from a much smaller set of measurements.

  Cavity VOLUME is computed by the paper's own method, the divergence theorem.
  The cavity floor (the molecular-surface patch) and its ceiling (the same patch
  pushed out to the envelope along each vertex normal) together bound a closed
  region. Choosing the vector field F = (x/3, y/3, z/3), whose divergence is
  exactly 1, turns the volume integral into a surface integral, so the volume
  equals the flux of F through that closed surface. Each floor triangle and the
  ceiling triangle above it bound a prism; a prism decomposes exactly into three
  tetrahedra, and their volumes are summed.

  B-FACTORS ARE DELIBERATELY NOT USED, following the paper. A bound drug holds
  the surrounding atoms still and lowers their B-factors, so a model trained on
  them would learn a signal that does not exist on the unbound proteins SCREEN
  is intended for.

EXAMPLE
  python code/compute_features.py --set-a work/set_a

WRITES
  work/set_a/features.csv    one row per cavity: identifiers, label, and all 156
                             attributes as columns

RESULT OBTAINED
  2,885 cavities described, 156 attributes each. 99 primary, 64 secondary,
  2,722 negative. Excluding the secondary cavities leaves 2,821 for training
  (the paper's figure is 1,286 = 99 + 1,187).

--------------------------------------------------------------------------------
code/train_evaluate.py -- baselines, the Random Forest, and the metrics
--------------------------------------------------------------------------------
ROLE
  The experiment itself. Six steps:

  1. The 64 secondary cavities are DROPPED. Their labels are ambiguous: in this
     data a primary cavity has on average 74% of its surface in drug contact
     while a secondary has 25%, so a secondary cavity is neither clearly
     drug-binding nor clearly not, and ambiguous labels teach ambiguous
     patterns. The paper drops its 61 for the same reason and reports that
     repeating the analysis with them included changes none of its conclusions.

  2. BASELINE 1: predict that the largest cavity in each protein is the
     drug-binding one. This is the rule the paper's method has to beat.

  3. BASELINE 2: predict drug binding above a cavity-volume cutoff, with the
     cutoff chosen to maximise mutual information with the true labels.

  4. RANDOM FOREST: 10,000 unpruned trees, each grown on a bootstrap sample of
     the cavities (drawn with replacement), considering a random subset of
     attributes at each split. The crucial part is how it is scored: each cavity
     is voted on ONLY by the trees whose bootstrap sample left it out -- its
     out-of-bag trees, about a third of the forest. Trees that trained on a
     cavity already know its answer, so their votes would flatter the result.
     The paper describes this as equivalent to a three-fold cross-validation.
     The fraction of out-of-bag trees voting "drug-binding" is that cavity's
     DRUGGABILITY INDEX (DI).

  5. CUTOFF AND METRICS: a single DI threshold, chosen to maximise mutual
     information between predicted and true labels, converts the indices into
     predictions. Then the balanced error rate, coverage, Matthews correlation
     and area under the ROC curve are computed once, over all cavities.

     Plain accuracy is not used and would be misleading: about 96% of these
     cavities are non-drug-binding, so a model that called every cavity negative
     would already score 96%. The balanced error rate averages the two error
     rates -- the miss rate on drug cavities and the false-alarm rate on the
     rest -- so neither class can hide the other.

  6. VARIABLE IMPORTANCE by permutation, and a model restricted to size and
     shape attributes, which is the paper's key comparison.

EXAMPLE
  python code/train_evaluate.py --features work/set_a/features.csv --out outputs

WRITES
  outputs/results.txt                 every number beside the paper's
  outputs/results.json                the same, machine-readable
  outputs/cavity_predictions.csv      every cavity's DI and prediction
  outputs/model.joblib                the trained forest, used on Set B
  outputs/roc_curves.png              reproduces the paper's Figure 4
  outputs/druggability_index.png      reproduces Figure 3
  outputs/rank_distribution.png       reproduces Figure 2
  outputs/variable_importance.png     reproduces Figure 5

--------------------------------------------------------------------------------
code/build_set_b.py -- the CSE 407 extension
--------------------------------------------------------------------------------
ROLE
  Applies Perola's four selection criteria to the PDB as it stands today, rather
  than inventing new ones, so the extended set is built by the same logic as the
  original. Section 8 describes it fully.

EXAMPLE
  python code/build_set_b.py --out work/set_b --limit 500 --exclude-set-a work/set_a

WRITES
  work/set_b/pdb/, work/set_b/ligands/     same layout as Set A
  work/set_b/set_b_summary.csv             what was selected, with affinity data
  work/set_b/filter_counts.txt             how many survived each filter
  work/set_b/query.json                    the exact query and the date it ran

--------------------------------------------------------------------------------
code/predict_set_b.py -- the external test
--------------------------------------------------------------------------------
ROLE
  Applies the forest trained on Set A to Set B. Because no Set B cavity was in
  any tree's training sample, ALL 10,000 trees vote, rather than the out-of-bag
  third used for Set A. The Set A DI cutoff is reused unchanged: re-tuning it on
  Set B would mean choosing a threshold with the test answers in hand, which is
  exactly what an external test exists to avoid.

EXAMPLE
  python code/predict_set_b.py --model outputs/model.joblib \
      --features work/set_b/features.csv --out outputs

WRITES
  outputs/set_b_results.txt / .json     the external test, beside Set A
  outputs/set_b_predictions.csv         every Set B cavity's DI and prediction
  outputs/set_b_roc.png                 the ROC curve on modern structures

--------------------------------------------------------------------------------
code/make_comparison.py -- the reproduction figure
--------------------------------------------------------------------------------
ROLE
  Reads the numbers produced above and draws them beside the published values.
  This is the single figure to look at to judge the reproduction.

EXAMPLE
  python code/make_comparison.py --out outputs

WRITES
  outputs/reproduction.png     three panels: headline metrics against the paper;
                               the forest against its baselines on both my data
                               and the paper's; and the external test


================================================================================
5. EVERY OUTPUT FILE: WHAT IT IS AND HOW TO READ IT
================================================================================

A NOTE ON TWO FOLDERS
  outputs/ is empty in the repository, as the submission asks, and
  runProject.py fills it. Because a full run takes about 90 minutes, the same
  files are also committed to reference_outputs/ so the results can be read
  immediately. The two are identical in content; nothing in the pipeline reads
  reference_outputs/, and running runProject.py reproduces every file in it.
  Every path below is written as outputs/..., and the same file is in
  reference_outputs/.

START HERE
  outputs/results.txt
      A plain-text table, every Set A number in a column beside the paper's.
      This is the reproduction in one page.

  outputs/reproduction.png
      The same comparison as a figure. The middle panel is the important one:
      four balanced error rates, mine and the paper's side by side, for the
      largest-cavity baseline, the volume baseline, the Random Forest and the
      size-and-shape-only model. The pattern -- forest far below both baselines,
      size-and-shape essentially level with the full model -- is the paper's
      conclusion, and it is the same in both sets of bars.

  outputs/set_b_results.txt
      The external test on 318 modern complexes.

THE FIGURES, AND THE PAPER FIGURES THEY CORRESPOND TO

  outputs/druggability_index.png   <->   paper Figure 3
      Every cavity's Druggability Index. Red points are drug-binding cavities,
      green are not, and the dashed line is the chosen cutoff. Read it as the
      hypothesis in one picture: the red points sit high and the green form a
      dense band near zero, so the attributes genuinely separate the classes.

  outputs/rank_distribution.png    <->   paper Figure 2
      How often the drug-binding cavity is the protein's largest, second
      largest, and so on. About 60% of drug-binding cavities are rank 1 here
      (the paper reports 71.7%), while non-drug cavities spread almost evenly
      across every rank. This is why size alone is a weak predictor: most drug
      cavities are large, but a great many large cavities bind nothing. The
      final green bar collects all cavities of rank 30 or higher.

  outputs/roc_curves.png           <->   paper Figure 4
      Random Forest 0.98, cavity volume 0.96, cavity rank 0.95 (paper: 0.97,
      0.90, 0.94). The forest's curve lies above both baselines throughout.

  outputs/variable_importance.png  <->   paper Figure 5
      The permutation importance of all 156 attributes. Circled points clear the
      significance threshold: 14 here, 18 in the paper, out of 156 and 408
      respectively. The shape of the answer is the same -- a small handful of
      attributes carries the signal.

  outputs/set_b_roc.png
      The same curve for the external test.

THE DATA BEHIND THE FIGURES
  outputs/results.json            every Set A number, machine-readable
  outputs/set_b_results.json      every Set B number
  outputs/cavity_predictions.csv  one row per Set A cavity: protein, rank, true
                                  label, Druggability Index, prediction
  outputs/set_b_predictions.csv   the same for Set B
  outputs/model.joblib            the trained forest, its attribute list and its
                                  cutoff, loadable with joblib.load


================================================================================
6. WHY THESE OUTPUTS REPRODUCE THE PAPER
================================================================================

A reproduction should recover the paper's CONCLUSIONS, not merely resemble its
numbers. The paper makes three claims, and each is tested here independently.

CLAIM 1 -- computed cavity properties beat the largest-cavity rule.
  Paper: 7.2% balanced error for the forest, 15.7% for the largest cavity.
  Here:  6.1% balanced error for the forest, 20.8% for the largest cavity.
  The forest cuts the baseline's error by roughly two thirds in the paper, and
  by roughly 70% here. The claim holds, and holds more strongly.

CLAIM 2 -- the properties that matter are those of size and shape.
  This is the paper's most interesting result, and the easiest to get wrong,
  because it is a claim about what the model does NOT need. The test is to
  retrain using only size and shape attributes and see whether performance
  survives.
  Paper: 7.4% against 7.2% with everything -- essentially unchanged.
  Here:  7.6% against 6.1% with everything -- essentially unchanged.
  In both cases a model given no chemistry at all performs about as well as one
  given all of it. Note what this is not: neither the paper nor this work
  assumed geometry would win. Chemistry was in the training set throughout; the
  classifier simply did not need much of it.

CLAIM 3 -- cavity detection itself finds the real binding site.
  Paper: the drug touches at least one detected cavity in all 99 proteins.
  Here:  99 of 99.
  This matters because it separates two possible failure modes. If detection
  missed binding sites, every later number would be meaningless. It does not.

The agreement is also closer than it needs to be, on measures that were never
tuned toward:

    error on drug-binding cavities        10.1%   (paper 11.1%)
    error on non-drug-binding cavities     2.0%   (paper  3.2%)
    area under the ROC curve                0.98  (paper  0.97)
    Matthews correlation                    0.73  (paper  0.77)

Finally, the strongest argument. This reproduction used DIFFERENT surface
software (MSMS, not GRASP), different atomic radii (Bondi), a different
electrostatics model (a damped Coulomb sum, not DelPhi), secondary structure
from a different source (the PDB's own records, not DSSP), curvature estimated
by a different method, roughly a third as many attributes (156, not 408), and
produced more than twice as many cavities per protein. If the paper's result
depended on any of those specifics, it should have broken. It did not. That
robustness is itself evidence that the original finding is real rather than an
artefact of one particular toolchain.


================================================================================
7. WHERE THIS IMPLEMENTATION DEPARTS FROM THE PAPER, AND WHY
================================================================================

SUBSTITUTED SOFTWARE

  GRASP -> MSMS.  The paper built its surfaces with GRASP, which is no longer
  distributed. MSMS (Sanner et al. 1996) computes the same object by the same
  definition -- the surface traced by a probe sphere rolled over the atoms --
  and outputs the vertices, triangles and per-vertex atom assignments the rest
  of the method needs.

  DelPhi -> a damped Coulomb sum.  The paper computed the electrostatic
  potential at each surface vertex with DelPhi, a Poisson-Boltzmann solver, from
  CHARMM22 partial charges. DelPhi is not freely available. The potential here
  is a distance-damped Coulomb sum over nearby atoms using a simplified
  partial-charge table. Same quantity, measured on the same surface, with a much
  cruder treatment of solvent screening. This is the weakest substitution and is
  the most likely reason my significant attributes are less purely geometric
  than the paper's (section 9).

  DSSP -> the PDB's HELIX and SHEET records.  Same assignment, taken from the
  depositors rather than recomputed from coordinates.

  GRASP curvature -> discrete curvature from the triangulation.  Gaussian
  curvature from the angle deficit, mean curvature from how the surface normal
  turns across each edge, then the paper's own formulas for K, H, curvedness R
  and shape index S.

  Out-of-bag permutation importance -> a held-out third.  The paper permutes
  each attribute among out-of-bag cases. scikit-learn does not expose per-tree
  out-of-bag indices through a stable public interface, so importance is instead
  measured on a held-out third of the PROTEINS (kept whole, so no protein
  appears on both sides of the split). The forest never saw them, which is the
  property the out-of-bag set provides.

CHOICES THE PAPER DOES NOT SPECIFY
  * Atomic radii: Bondi's published van der Waals radii. The paper does not list
    the radius set GRASP used.
  * Triangulation density: 3 vertices per square Angstrom.
  * Metal ions, including zinc, are removed with the other non-protein atoms.
    24 of these 99 complexes have zinc in the active site, so this slightly
    enlarges those pockets. Perola's own preparation kept them. This is a stated
    choice, not an oversight.
  * All protein chains are kept, including copies distant from the drug.
  * Expansion tie-break: a removed vertex touching two cavities joins the larger.
  * Drug contact distance: 4.0 A, the value the paper itself uses in its CASTp
    comparison.

ADDED: THE MINIMUM CAVITY AREA
  --min-area 10 discards cavities whose floor area is below 10 square
  Angstroms. This is not in the paper. It is needed because MSMS at 3
  vertices/A^2 resolves single-atom dents that GRASP evidently did not: without
  it this pipeline finds 57.5 cavities per protein against the paper's 13.6.
  The filter also fixes a second problem it took some work to diagnose. A tiny
  surface fragment that happens to lie entirely under the drug scores a 100%
  contact fraction and therefore beats the real pocket under the "largest
  fraction of surface in contact" rule used to pick the primary cavity. Before
  filtering, the primary cavity in 2pcp was ranked 128th by area. Filtering
  raises the agreement between the primary cavity and the largest cavity from
  54/99 to 59/99.

  Even with the filter, 29.1 cavities per protein remain against the paper's
  13.6. A coarser triangulation would close the remaining gap; it was not
  pursued because the downstream conclusions are already reproduced and the
  steeper class imbalance it causes makes the matching error rates harder to
  achieve, not easier.

ATTRIBUTE COUNT: 156 RATHER THAN 408
  The paper's 408 attributes are not 408 distinct measurements. They are a much
  smaller set of measurements, each turned into several statistics -- average,
  standard deviation, minimum, maximum, entropy, and histogram bins. This
  implementation computes the same measurements across all eight categories with
  fewer histogram bins per measurement. The size-and-shape-only comparison in
  section 6 uses 80 of the 156.


================================================================================
8. THE CSE 407 EXTENSION: A MODERN DATA SET
================================================================================

The graduate requirement is to reproduce the project on current PDB files, or a
properly defined subset. Perola selected his complexes in 2004. Rather than
inventing new criteria, this extension re-runs HIS criteria against the PDB as
it stands now, so Set B is built by the same logic as Set A.

  (1) a diverse set of proteins -- the PDB search returns one representative per
      30% sequence-identity cluster, so hundreds of near-identical kinases
      cannot flood the set
  (2) drug-like ligands -- molecular weight 200-600 and 1-12 rotatable bonds,
      the range of orally delivered drugs in the Physicians' Desk Reference;
      rotatable bonds counted with RDKit
  (3) high-quality structures -- X-ray, resolution below 3.0 A
  (4) measured binding data -- an affinity recorded in PDBBind, Binding MOAD or
      BindingDB

Two steps Perola did not need:
  * ions, buffers and cofactors removed by name, since a molecular-weight filter
    alone lets some of them through
  * Set A's own entries excluded, so Set B is a genuine external test rather
    than a test on what the model already learned

data/set_b/query.json records the exact search and the date it was run, so the
selection is reproducible; data/set_b/filter_counts.txt records how many
structures survived each filter.

RESULT

                              Set B        Set A        paper
    proteins                    318           99           99
    cavities tested          14,591        2,821        1,286
    coverage                  82.4%        89.9%        88.9%
    balanced error rate       10.6%         6.1%         7.2%
    Matthews correlation       0.51         0.73         0.77
    area under ROC curve       0.93         0.98         0.97

Performance degrades, which is expected: 99 proteins cover a narrow slice of
protein space and Set B spans roughly three times as many families.

The comparison that matters is on Set B itself, where both methods see identical
data:

    Set A model, applied to Set B           10.6% balanced error
    largest-cavity rule, on Set B           21.5% balanced error

A model trained on 99 complexes in 2006 still halves the error of the naive rule
on 318 proteins deposited since, with its decision threshold fixed in advance
and no retraining. The geometric signature of a drug-binding cavity is stable
across twenty years of new structures.


================================================================================
9. KNOWN LIMITATIONS
================================================================================

  1. Cavity granularity. 29.1 cavities per protein against the paper's 13.6,
     even after the minimum-area filter. The cause is a finer triangulation than
     GRASP produced. It inflates the number of negatives and so steepens the
     class imbalance.

  2. Volume scale. The volume baseline's optimal cutoff is 8,411 A^3 here
     against the paper's 328 A^3, because floor area and ceiling height are both
     computed from the finer mesh. The relative finding survives -- the volume
     baseline still outperforms the rank baseline, as in the paper -- but the
     absolute volumes are not comparable to the published ones.

  3. Variable importance differs in detail. 14 of 156 attributes are significant
     here against 18 of 408 in the paper, and 64% of mine are size or shape
     against nearly all of the paper's. Hydrophobicity histogram bins rank
     highest here where the paper had cavity rank and residue counts. The most
     likely explanation is the substituted electrostatics: with a cruder
     potential, hydrophobicity may be carrying signal that DelPhi-based
     attributes carried in the original.

  4. The CASTp comparison in the paper's Table II is not reproduced. CASTp is a
     separate cavity-detection program and comparing against it was out of scope
     here.

  5. Set B's labels inherit the assumption that the ligand with recorded binding
     affinity is "the drug". For entries with several bound ligands this is a
     reasonable rule but not an infallible one.


================================================================================
REFERENCES
================================================================================

Nayal M, Honig B. On the nature of cavities on protein surfaces: application to
  the identification of drug-binding sites. Proteins 63:892-906 (2006).
  Included as OriginalPaper.pdf.

Perola E, Walters WP, Charifson PS. A detailed comparison of current docking and
  scoring methods on systems of pharmaceutical relevance. Proteins 56:235-249
  (2004). Source of the 100 complexes; Table I is transcribed in
  data/set_a_perola_table1.csv.

Sanner MF, Olson AJ, Spehner JC. Reduced surface: an efficient way to compute
  molecular surfaces. Biopolymers 38:305-320 (1996). MSMS.

Breiman L. Random forests. Machine Learning 45:5-32 (2001).
