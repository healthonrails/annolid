"""Built-in showcase presets for declarative Annolid explainer storyboards."""

from __future__ import annotations

from annolid.domain.explainer_video import (
    ExplainerStoryboardSpec,
    HistoricalFigure,
    SUPPORTED_EXPLAINER_PALETTES,
    StoryAside,
    StoryboardBeatSpec,
    StoryboardSceneSpec,
    _slugify,
)


def list_explainer_presets() -> list[dict[str, str]]:
    """Return metadata for built-in 3Blue1Brown + Andrew Ng explainer presets."""
    return [
        {
            "id": "softmax_3b1b",
            "title": "Softmax & Temperature (Woven Story + Live Dial)",
            "description": "6-scene masterclass weaving Bridle (1989), Boltzmann (1868), real FP16 NaN overflow failures, and FlashAttention naturally across notation, equation anatomy, live ValueTracker temperature dial, and Safe Softmax derivation.",
        },
        {
            "id": "linear_transform",
            "title": "Matrices as Moving Space (With Apollo 11 Gimbal Lock)",
            "description": "5-scene geometric linear algebra arc weaving Grassmann (1844) and Cayley (1858) into live 2x2 grid warps, an Apollo 11 (1969) gimbal-lock near-miss case study, and eigenvector anatomy.",
        },
        {
            "id": "gradient_descent",
            "title": "Gradient Descent & Slopes (Cauchy to Exploding Gradients)",
            "description": "5-scene optimization lesson weaving Cauchy (1847) and Robbins & Monro (1951) across equation anatomy, a live rolling tangent curve, and a real-world exploding learning-rate failure & fix case study.",
        },
        {
            "id": "concept_starter",
            "title": "Blank Concept Template (Woven Story + Case Study)",
            "description": "Clean 5-scene arc (Hook -> Equation Anatomy -> Live Dynamics -> Real-World Failure/Triumph Case Study -> Summary) with woven origin cameos and zero isolated history dumps.",
        },
    ]


def _build_linear_transform_preset(
    *, topic: str | None, pal: str
) -> ExplainerStoryboardSpec:
    title = topic or "Matrices as Moving Space: Linear Transformations & Eigenvectors"
    return ExplainerStoryboardSpec(
        title=title,
        subtitle="Seeing matrix multiplication as warping space, not a grid of numbers",
        brand_label="LINEAR ALGEBRA",
        output_filename=f"{_slugify(title)}.mp4",
        palette=pal,
        description_summary=(
            "A geometric visual walkthrough of matrices as linear "
            "transformations of space, determinant area scaling, and eigenvectors."
        ),
        key_takeaways=[
            "A matrix records exactly where the unit basis vectors i-hat and j-hat land.",
            "The determinant measures the signed area scaling factor of the warped grid.",
            "Eigenvectors stay on their own span and are simply stretched by lambda.",
        ],
        x_hashtags=[
            "#LinearAlgebra",
            "#MathExplainer",
            "#MachineLearning",
            "#Annolid",
        ],
        characters=[
            HistoricalFigure(
                id="grassmann",
                name="Hermann Grassmann",
                years="1844",
                location="Stettin, Prussia",
                role="Schoolteacher & Mathematician",
                life_hook="A high-school teacher whose 1844 vector-space masterpiece went almost unread for decades — until physicists rediscovered he had invented linear geometry.",
                color="#58C4DD",
            ),
            HistoricalFigure(
                id="cayley",
                name="Arthur Cayley",
                years="1858",
                location="London, UK",
                role="Lawyer & Mathematician",
                life_hook="Practiced law for 14 years while writing 250 math papers on the side — turning chained space warps into matrix multiplication.",
                color="#F7D060",
            ),
        ],
        scenes=[
            StoryboardSceneSpec(
                id="01_hook",
                template="title_hook",
                chapter_title="What Does Multiplying by a Matrix Really Mean?",
                short_tab="Hook",
                eyebrow="STEP 1 · THE GEOMETRIC QUESTION",
                accent="cyan",
                concept_goal="Reframe a matrix from a static table of numbers into a smooth motion of space.",
                story_aside=StoryAside(
                    figure_id="grassmann",
                    story_kind="origin",
                    anecdote="In 1844, high-school teacher Hermann Grassmann pictured vectors and warps geometrically long before matrix notation caught on.",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Most of us first meet matrix multiplication as a tedious recipe of rows times columns — completely hiding the geometric insight Hermann Grassmann saw in 1844.",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "What if instead, every matrix is a choreographed motion that stretches, shears, and rotates the entire coordinate plane?",
                    ),
                ],
                payload={
                    "question": "What happens to EVERY point in space when you multiply by a matrix A?",
                    "hero_tex": r"A\,\vec{v} \;=\; x\,\hat{\imath}' \;+\; y\,\hat{\jmath}'",
                    "subtitle": "Track just TWO basis vectors, and the entire plane follows automatically.",
                    "era_note": "From Grassmann's 1844 geometric dream to every 3D engine and neural layer today.",
                },
            ),
            StoryboardSceneSpec(
                id="02_grid_warp",
                template="linear_transform",
                chapter_title="Watch Space Warp: Columns Are Where Basis Vectors Land",
                short_tab="Grid Warp",
                eyebrow="STEP 2 · LIVE GEOMETRIC DYNAMICS",
                accent="green",
                concept_goal="See grid lines stay parallel & evenly spaced while i-hat and j-hat dictate the warp.",
                story_aside=StoryAside(
                    figure_id="cayley",
                    story_kind="eureka",
                    anecdote="Practicing London lawyer Arthur Cayley packaged space warps into rectangular arrays in 1858 so chaining two motions became one product.",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Start with the standard coordinate plane: green i-hat points right to one zero, and coral j-hat points up to zero one.",
                        param_target=0.0,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Apply Arthur Cayley's compact matrix two one, zero one point five — every grid line stays straight, parallel, and evenly spaced!",
                        param_target=1.0,
                        param_frac_start=0.05,
                        param_frac_end=0.82,
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "The yellow unit square stretches into a parallelogram of area three — that exact number three is the determinant of A!",
                        param_target=1.0,
                        focus="det",
                    ),
                ],
                payload={
                    "matrix": [[2.0, 1.0], [0.0, 1.5]],
                    "matrix_label": r"A = \begin{bmatrix} 2.0 & 1.0 \\ 0.0 & 1.5 \end{bmatrix}",
                    "test_vector": [1.0, 1.0],
                    "x_range": [-4.0, 5.0, 1.0],
                    "y_range": [-3.0, 4.0, 1.0],
                    "insight_note": r"Column 1 = landing spot of $\hat{\imath}'$ $(2, 0)$. Column 2 = landing spot of $\hat{\jmath}'$ $(1, 1.5)$. Area scales by $\det(\mathbf{A}) = 3.0$!",
                },
            ),
            StoryboardSceneSpec(
                id="03_apollo_gimbal_case_study",
                template="case_study",
                chapter_title="Apollo 11's Near-Miss: When a Rotation Matrix Loses a Dimension",
                short_tab="Apollo 11",
                eyebrow="STEP 3 · REAL-WORLD NEAR MISS (JULY 1969)",
                accent="red",
                concept_goal="Feel why a singular determinant det = 0 is a real aerospace danger, not textbook trivia.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "In July 1969, while Neil Armstrong and Buzz Aldrin walked on the Moon, Houston suddenly warned Michael Collins in lunar orbit that Columbia was nearing gimbal lock!",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "When two rings on Apollo's three-axis inertial platform align parallel, the rotation Jacobian becomes singular — determinant hits zero and an entire axis of motion vanishes!",
                        focus="1",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Collins steered away and famously joked: send me a fourth gimbal for Christmas! Modern spacecraft and robots dodge this trap with full rotation matrices and unit quaternions.",
                        focus="2",
                    ),
                ],
                payload={
                    "story_kind": "near_miss",
                    "incident": "Apollo 11 Command Module Columbia — Gimbal Lock Warning",
                    "year": "July 1969",
                    "location": "Lunar Orbit · NASA / MIT Draper Lab",
                    "what_happened": "While orbiting alone above the Moon, Michael Collins received an urgent CapCom alert: Columbia's 3-gimbal inertial platform was drifting close to gimbal lock, which could tumble the spacecraft's navigation reference.",
                    "formula_tex": r"\det(\mathbf{J}_{\text{Euler}}) = \cos\theta \;\xrightarrow{\theta \to 90^\circ}\; 0 \quad (\text{Rank Drops } 3 \to 2!)",
                    "math_cause": r"At middle-gimbal pitch $\theta \to 90^\circ$, two rotation axes collapse onto the exact same line — making the mapping singular ($\det = 0$) and erasing one full degree of freedom.",
                    "resolution": "Collins maneuvered back safely and radioed his famous quip: 'How about sending me a fourth gimbal for Christmas?' Today, spacecraft and 3D engines use full $SO(3)$ matrices and quaternions to eliminate singularities.",
                    "quote": "How about sending me a fourth gimbal for Christmas?",
                    "quote_attribution": "Michael Collins, Apollo 11 Command Module Pilot (July 1969)",
                },
            ),
            StoryboardSceneSpec(
                id="04_eigen_anatomy",
                template="equation_anatomy",
                chapter_title="Anatomy of the Eigenvector Equation",
                short_tab="Av = λv",
                eyebrow="STEP 4 · EQUATION BREAKDOWN",
                accent="violet",
                concept_goal="Break A v = lambda v into four intuitive physical roles, one symbol per beat.",
                story_aside=StoryAside(
                    name="PageRank Triumph",
                    years="1998",
                    location="Stanford",
                    story_kind="triumph",
                    anecdote="Modeling the entire web as a giant transition matrix turned ranking billions of pages into finding one dominant eigenvector!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "During a grid warp, almost every vector gets knocked off its original line — except special invariant axes captured by A v equals lambda v.",
                        focus="vec_v",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "A is the full geometric transformation warping all of space at once, while v is an invariant direction that refuses to rotate off its own line.",
                        focus="mat_a",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "And lambda is a single scalar stretch factor telling us how much eigenvector v grows, shrinks, or flips — landing right back on its own span!",
                        focus="lam",
                    ),
                    StoryboardBeatSpec(
                        "b4",
                        "Both the input vector v and its output on the right share the exact same line — the same trick Google used in 1998 to rank the web via PageRank!",
                        focus="vec_v_rhs",
                    ),
                ],
                payload={
                    "equation_name": "THE EIGENVALUE EQUATION",
                    "terms": [
                        {
                            "id": "mat_a",
                            "tex": r"A",
                            "label": "Linear Warp",
                            "intuition": "The transformation matrix moving every point in space simultaneously.",
                            "color": "#58C4DD",
                            "example": r"Our $2\times 2$ shear-stretch matrix $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 0 & 1.5 \end{bmatrix}$.",
                        },
                        {
                            "id": "vec_v",
                            "tex": r"\vec{v}",
                            "label": "Invariant Direction",
                            "intuition": "A special axis that never gets knocked off its own span during the warp.",
                            "color": "#83C167",
                            "example": r"$\vec{v} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$ stays purely horizontal along the $x$-axis!",
                        },
                        {
                            "id": "lam",
                            "tex": r"\lambda",
                            "label": "Stretch Factor",
                            "intuition": "A plain scalar number — replacing a full matrix multiply with simple scaling.",
                            "color": "#F7D060",
                            "example": r"$\lambda = 2.0$ doubles the length of $\begin{bmatrix} 1 \\ 0 \end{bmatrix}$ cleanly.",
                            "operator_before": "=",
                        },
                        {
                            "id": "vec_v_rhs",
                            "tex": r"\vec{v}",
                            "label": "Same Direction",
                            "intuition": r"The output lands right back on the exact line spanned by $\vec{v}$.",
                            "color": "#9A72AC",
                            "example": r"$A\begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 2 \\ 0 \end{bmatrix} = 2\begin{bmatrix} 1 \\ 0 \end{bmatrix}$.",
                        },
                    ],
                },
            ),
            StoryboardSceneSpec(
                id="05_summary",
                template="summary_takeaways",
                chapter_title="Geometric Intuition You Can Keep Forever",
                short_tab="Summary",
                eyebrow="STEP 5 · MASTER TAKEAWAY",
                accent="teal",
                concept_goal="Consolidate the three geometric anchors of linear transformations.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Whenever you see a matrix equation, picture moving space first and arithmetic second: columns track basis vectors, determinant guards against collapse, and eigenvectors reveal the hidden axes.",
                    )
                ],
                payload={
                    "master_tex": r"A\,\vec{v} = \lambda\,\vec{v}, \qquad \mathrm{Area}' = |\det(A)| \cdot \mathrm{Area}",
                    "golden_rules": [
                        {
                            "title": "Read Columns as Destinations",
                            "detail": "Column 1 is where i-hat lands; column 2 is where j-hat lands.",
                            "color": "#83C167",
                        },
                        {
                            "title": "Determinant = Area Multiplier",
                            "detail": "det(A) = 0 means space got squished onto a lower-dimensional line or point.",
                            "color": "#F7D060",
                        },
                        {
                            "title": "Eigenvectors Simplify Dynamics",
                            "detail": r"Along an eigenvector, applying $A^n$ reduces to simple scalar multiplication $\lambda^n$.",
                            "color": "#58C4DD",
                        },
                    ],
                },
            ),
        ],
    )


def _build_gradient_descent_preset(
    *, topic: str | None, pal: str
) -> ExplainerStoryboardSpec:
    title = topic or "Gradient Descent Explained: Slopes, Step Sizes & Intuition"
    return ExplainerStoryboardSpec(
        title=title,
        subtitle="One equation, one rolling ball, and the engine behind every trained neural network",
        brand_label="OPTIMIZATION · STEP BY STEP",
        output_filename=f"{_slugify(title)}.mp4",
        palette=pal,
        description_summary=(
            "Step-by-step visual explanation of Gradient "
            "Descent: historical roots from Cauchy to Adam, equation anatomy, and "
            "live tangent-line dynamics."
        ),
        key_takeaways=[
            "The derivative tells you which direction points uphill; subtract it to step downhill.",
            "Learning rate eta scales every step: too tiny stalls, too huge overshoots.",
            "Modern optimizers like Adam adapt the step size per parameter automatically.",
        ],
        x_hashtags=["#GradientDescent", "#DeepLearning", "#Calculus", "#Annolid"],
        characters=[
            HistoricalFigure(
                id="cauchy",
                name="Augustin-Louis Cauchy",
                years="1847",
                location="Paris, France",
                role="Mathematician & Astronomer",
                life_hook="Invented steepest descent in 1847 to solve stubborn nonlinear celestial orbit equations without painful algebraic elimination.",
                color="#58C4DD",
            ),
            HistoricalFigure(
                id="robbins_monro",
                name="Robbins & Monro",
                years="1951",
                location="Chapel Hill, NC",
                role="Mathematical Statisticians",
                life_hook="Proved that noisy mini-batch estimates still converge to the optimum — making large-scale SGD possible.",
                color="#F7D060",
            ),
        ],
        scenes=[
            StoryboardSceneSpec(
                id="01_hook",
                template="title_hook",
                chapter_title="How Does a Network Find the Bottom of a Foggy Valley?",
                short_tab="Hook",
                eyebrow="STEP 1 · INTUITION FIRST",
                accent="cyan",
                concept_goal="Frame training as feeling the local slope downhill in the fog.",
                story_aside=StoryAside(
                    figure_id="cauchy",
                    story_kind="origin",
                    anecdote="In 1847, Cauchy couldn't solve 6-variable celestial orbit equations analytically — so he slid downhill step by step using partial derivatives!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Imagine standing on a foggy mountain valley with millions of hills, trying to reach the lowest point without a map — the exact puzzle Augustin-Louis Cauchy faced computing asteroid orbits in 1847!",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "All you can feel is the slope beneath your boots — and that single local measurement powers almost all of modern AI.",
                    ),
                ],
                payload={
                    "question": "With millions of weights and no global map, which step lowers the loss?",
                    "hero_tex": r"\theta_{t+1} \;=\; \theta_t \;-\; \eta\,\nabla_{\theta}\mathcal{L}(\theta_t)",
                    "subtitle": "Feel the local slope, take a measured step opposite to it, and repeat.",
                    "era_note": "Born in 1847 celestial mechanics, now training trillion-parameter neural networks.",
                },
            ),
            StoryboardSceneSpec(
                id="02_anatomy",
                template="equation_anatomy",
                chapter_title="Dissecting the Gradient Descent Update Rule",
                short_tab="Equation",
                eyebrow="STEP 2 · EQUATION ANATOMY",
                accent="green",
                concept_goal="Understand each of the 4 symbols in the update rule independently.",
                story_aside=StoryAside(
                    figure_id="robbins_monro",
                    story_kind="eureka",
                    anecdote="In 1951, Robbins & Monro proved you don't need the exact whole-dataset slope — noisy mini-batches still converge!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Let's pull Cauchy's famous update rule apart into four crystal-clear pieces — producing our next weights theta sub t plus one.",
                        focus="theta_next",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Start from theta sub t, your model's current guess on the loss landscape.",
                        focus="theta_now",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Measure the gradient nabla L — positive means uphill to the right, and as Robbins and Monro proved in 1951, even a noisy mini-batch slope works!",
                        focus="grad",
                    ),
                    StoryboardBeatSpec(
                        "b4",
                        "Multiply by the learning rate eta and SUBTRACT, guaranteeing every step moves downhill!",
                        focus="lr",
                    ),
                ],
                payload={
                    "equation_name": "GRADIENT DESCENT UPDATE RULE",
                    "terms": [
                        {
                            "id": "theta_next",
                            "tex": r"\theta_{t+1}",
                            "label": "Next Weights",
                            "intuition": "Updated parameters after one downhill step.",
                            "color": "#5CD0B3",
                            "example": "Moves from 2.50 -> 2.15 toward the valley floor.",
                        },
                        {
                            "id": "theta_now",
                            "tex": r"\theta_t",
                            "label": "Current Guess",
                            "intuition": "Where your model sits on the loss landscape right now.",
                            "color": "#58C4DD",
                            "example": "Start at theta = 2.50 where loss is high.",
                            "operator_before": "=",
                        },
                        {
                            "id": "lr",
                            "tex": r"\eta",
                            "label": "Learning Rate",
                            "intuition": "Step-size dial: too tiny crawls forever; too huge bounces out of the valley!",
                            "color": "#F7D060",
                            "example": "eta = 0.10 takes a smooth controlled stride.",
                            "operator_before": "-",
                        },
                        {
                            "id": "grad",
                            "tex": r"\nabla_{\theta}\mathcal{L}(\theta_t)",
                            "label": "Local Slope",
                            "intuition": "Vector pointing steepest UPHILL — subtracting it sends us strictly DOWNHILL.",
                            "color": "#FC6255",
                            "example": "Positive slope +3.5 -> subtract -> step LEFT!",
                        },
                    ],
                },
            ),
            StoryboardSceneSpec(
                id="03_live_tangent",
                template="function_dynamics",
                chapter_title="Watch the Tangent Slope Guide the Ball Downhill",
                short_tab="Live Slope",
                eyebrow="STEP 3 · LIVE CALCULUS DYNAMICS",
                accent="amber",
                concept_goal="Watch the tangent line flatten smoothly to zero as theta reaches the minimum.",
                story_aside=StoryAside(
                    figure_id="cauchy",
                    story_kind="origin",
                    anecdote="Cauchy bypassed huge matrix inversions by letting the local tangent slope steer each step automatically!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Here is a smooth loss valley L of theta. Start high on the right at two point six, where the green tangent slope is steep and positive.",
                        param_target=2.6,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Because the slope is positive, subtracting eta times slope pushes theta smoothly leftward down the wall!",
                        param_target=0.8,
                        param_frac_start=0.05,
                        param_frac_end=0.85,
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Right at the bottom near zero, the tangent line goes completely horizontal — slope equals zero, and the ball rests at the minimum!",
                        param_target=-0.18,
                        param_frac_start=0.08,
                        param_frac_end=0.85,
                    ),
                ],
                payload={
                    "expr": "0.35 * x**2 + 0.28 * sin(1.6 * x) + 0.45",
                    "x_range": [-3.5, 3.5, 1.0],
                    "y_range": [-0.5, 4.0, 1.0],
                    "x_label": "θ",
                    "y_label": "L(θ)",
                    "param_name": "θ",
                    "param_label": "Current Parameter θ",
                    "param_initial": 2.6,
                    "param_min": -3.0,
                    "param_max": 3.0,
                    "param_fmt": "{:+.2f}",
                    "param_mode": "tangent_x",
                    "fill_under": True,
                    "show_tangent": True,
                    "formula_tex": r"\mathcal{L}(\theta) = 0.35\theta^2 + 0.28\sin(1.6\theta) + 0.45",
                    "insight_note": "Steep tangent => large step! Flat tangent at the valley floor => gradient vanishes and updates settle smoothly.",
                },
            ),
            StoryboardSceneSpec(
                id="04_lr_failure_case_study",
                template="case_study",
                chapter_title="Why Deep Networks Exploded — And How Adaptive Steps Saved Training",
                short_tab="Overshoot",
                eyebrow="STEP 4 · REAL FAILURE & ENGINEERING FIX",
                accent="red",
                concept_goal="Understand why oversized learning rates diverge geometrically and how modern optimizers tame them.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Every ML engineer has watched a promising overnight training run suddenly spike from smooth loss straight to infinity and NaN!",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "In a curved valley of sharpness L, any step size eta larger than two over L flips the error sign and amplifies it every single step — bouncing exponentially up the canyon walls!",
                        focus="1",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Pairing 1986 backpropagation with warmup schedules, gradient clipping, and adaptive per-weight step sizes like Adam and AdamW turned fragile divergence into reliable modern AI training!",
                        focus="2",
                    ),
                ],
                payload={
                    "story_kind": "failure",
                    "incident": "Divergent Loss & Exploding Gradients in Deep Training",
                    "year": "1986 → Modern AI",
                    "location": "Neural Network Optimization",
                    "what_happened": "When a learning rate exceeds the local curvature limit or steep unnormalized layers multiply derivatives together, a single aggressive update catapults weights up the opposite canyon wall until floating-point loss hits NaN.",
                    "formula_tex": r"\eta > \frac{2}{L} \;\Longrightarrow\; |1 - \eta L| > 1 \;\Longrightarrow\; \|\theta_t - \theta^\star\| \to \infty",
                    "math_cause": r"On a quadratic canyon $\frac{1}{2}L\theta^2$, each step multiplies error by $(1 - \eta L)$ — crossing $\eta = 2/L$ turns stable decay into runaway geometric explosion!",
                    "resolution": "Linear warmup, gradient clipping, normalization layers, and adaptive momentum optimizers (Adam / AdamW) keep every parameter's effective step safely inside the stability zone.",
                },
            ),
            StoryboardSceneSpec(
                id="05_summary",
                template="summary_takeaways",
                chapter_title="Gradient Descent Master Checklist",
                short_tab="Summary",
                eyebrow="STEP 5 · PRACTICAL RULES",
                accent="teal",
                concept_goal="Retain the three practical rules for diagnosing training curves.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Remember three things when training any model: watch your learning rate schedule, normalize inputs so valleys are round instead of narrow canyons, and inspect loss curves early.",
                    )
                ],
                payload={
                    "master_tex": r"\theta_{t+1} = \theta_t - \eta \nabla_{\theta}\mathcal{L}(\theta_t)",
                    "golden_rules": [
                        {
                            "title": "Tune Learning Rate First",
                            "detail": "Diverging loss means eta is too high; flat sluggish loss means eta is too low.",
                            "color": "#F7D060",
                        },
                        {
                            "title": "Use Mini-Batches (SGD / AdamW)",
                            "detail": "Fast noisy updates escape shallow traps and scale to millions of examples.",
                            "color": "#58C4DD",
                        },
                        {
                            "title": "Warmup + Cosine Decay",
                            "detail": "Start gently while gradients stabilize, then anneal smoothly into the valley floor.",
                            "color": "#83C167",
                        },
                    ],
                },
            ),
        ],
    )


def _build_concept_starter_preset(
    *, topic: str | None, pal: str
) -> ExplainerStoryboardSpec:
    title = topic or "Your Concept Explained Step by Step"
    return ExplainerStoryboardSpec(
        title=title,
        subtitle="Intuition, history, equation anatomy, and live visual dynamics",
        brand_label=f"{(topic or 'CONCEPT').upper()[:18]} · STEP BY STEP",
        output_filename=f"{_slugify(title)}.mp4",
        palette=pal,
        description_summary=f"A step-by-step visual explainer on {title}.",
        key_takeaways=[
            "Start from the real problem and historical motivation.",
            "Break the core equation into named, color-coded pieces.",
            "Watch parameters move continuously to build deep geometric intuition.",
        ],
        x_hashtags=["#MachineLearning", "#Math", "#Annolid"],
        scenes=[
            StoryboardSceneSpec(
                id="01_hook",
                template="title_hook",
                chapter_title=f"Why Does {topic or 'This Idea'} Exist?",
                short_tab="Hook",
                eyebrow="STEP 1 · CURIOSITY HOOK",
                accent="cyan",
                concept_goal="Pose the single crisp question this concept solves.",
                story_aside=StoryAside(
                    name="Origin Spark",
                    years="First Breakthrough",
                    story_kind="origin",
                    anecdote="Introduce the human puzzle or discoverer right here — never dump all history onto a separate Slide 2!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        f"Before writing any equation for {topic or 'this idea'}, let's ask the real question that forced people to invent it.",
                    ),
                ],
                payload={
                    "question": f"What real problem does {topic or 'this concept'} solve?",
                    "hero_tex": r"f(x; \theta) = \frac{1}{1 + e^{-\theta x}}",
                    "subtitle": "Weave human stories and real-world stakes naturally into every step.",
                    "era_note": "Replace with your motivating puzzle or turning-point discovery.",
                },
            ),
            StoryboardSceneSpec(
                id="02_equation",
                template="equation_anatomy",
                chapter_title="Breaking the Equation into Components",
                short_tab="Anatomy",
                eyebrow="STEP 2 · EQUATION ANATOMY",
                accent="green",
                concept_goal="Explain each term of the main equation one at a time.",
                story_aside=StoryAside(
                    name="Key Insight",
                    story_kind="eureka",
                    anecdote="Attach the exact historical breakthrough right next to the symbol or term it unlocked!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Here is the complete formula — let's unpack each colored piece one by one.",
                        focus=None,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "First, the output y stays bounded cleanly as input x enters.",
                        focus="term_a",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Second, the scale parameter theta controls steepness and sensitivity.",
                        focus="term_b",
                    ),
                ],
                payload={
                    "equation_name": "CORE EQUATION ANATOMY",
                    "terms": [
                        {
                            "id": "term_a",
                            "tex": r"y",
                            "label": "Output",
                            "intuition": "The bounded response produced by the transformation.",
                            "color": "#83C167",
                            "example": "Always lies cleanly between 0 and 1.",
                        },
                        {
                            "id": "term_b",
                            "tex": r"\frac{1}{1 + e^{-\theta x}}",
                            "label": "Smooth Gate",
                            "intuition": "Maps any real score x smoothly into a probability controlled by theta.",
                            "color": "#58C4DD",
                            "example": "At x = 0, output is exactly 0.5.",
                            "operator_before": "=",
                        },
                    ],
                },
            ),
            StoryboardSceneSpec(
                id="03_dynamics",
                template="function_dynamics",
                chapter_title="Live Parameter Dynamics",
                short_tab="Dynamics",
                eyebrow="STEP 3 · WATCH IT MOVE",
                accent="violet",
                concept_goal="See how turning the key parameter reshapes the curve continuously.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "At moderate slope one, the curve transitions smoothly across zero.",
                        param_target=1.0,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Increase the slope parameter to four, and the curve sharpens into a step!",
                        param_target=4.0,
                    ),
                ],
                payload={
                    "expr": "sigmoid(p * x)",
                    "x_range": [-5.0, 5.0, 1.0],
                    "y_range": [-0.2, 1.2, 0.2],
                    "x_label": "x",
                    "y_label": "σ(θx)",
                    "param_name": "θ",
                    "param_label": "Steepness Parameter θ",
                    "param_initial": 1.0,
                    "param_min": 0.3,
                    "param_max": 5.0,
                    "param_fmt": "{:.2f}",
                    "param_mode": "curve_param",
                    "fill_under": True,
                    "formula_tex": r"\sigma(\theta x) = \frac{1}{1 + e^{-\theta x}}",
                    "insight_note": "One parameter dial turns a gentle probability transition into a crisp binary decision boundary.",
                },
            ),
            StoryboardSceneSpec(
                id="04_case_study",
                template="case_study",
                chapter_title="When the Math Matters: Real-World Triumph or Failure",
                short_tab="Case Study",
                eyebrow="STEP 4 · REAL-WORLD STAKES",
                accent="amber",
                concept_goal="Ground the math in a verified real-world failure, near-miss, or engineering triumph.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Replace this beat with a concrete real-world incident, surprise, or engineering challenge where this concept was put to the test.",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Reveal the hidden mathematical mechanism in crisp LaTeX so viewers immediately see WHY it failed or succeeded.",
                        focus="1",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Close with the fix or breakthrough that changed how scientists and engineers build systems today.",
                        focus="2",
                    ),
                ],
                payload={
                    "story_kind": "triumph",
                    "incident": "Verified Real-World Failure, Near-Miss, or Breakthrough",
                    "year": "Year",
                    "location": "Lab / Mission / Industry",
                    "what_happened": "Describe the concrete real-world stakes, people, and surprise moment that make the viewer lean in.",
                    "formula_tex": r"\sigma'(\theta x) = \theta\,\sigma(\theta x)\bigl(1 - \sigma(\theta x)\bigr)",
                    "math_cause": r"Show the exact mathematical limit or saturation behavior behind what happened (e.g., $\sigma'(\theta x) \to 0$ when $|\theta x| \gg 1$).",
                    "resolution": "Explain how engineers resolved the pitfall or turned the principle into a lasting triumph.",
                },
            ),
            StoryboardSceneSpec(
                id="05_summary",
                template="summary_takeaways",
                chapter_title="Master Summary & Key Takeaways",
                short_tab="Summary",
                eyebrow="STEP 5 · RECAP",
                accent="teal",
                concept_goal="Summarize the one visual intuition to carry forward.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Keep the geometric picture in mind, and the algebra becomes effortless to recall and apply.",
                    )
                ],
                payload={
                    "master_tex": r"\sigma(\theta x) = \frac{1}{1 + e^{-\theta x}}",
                    "golden_rules": [
                        {
                            "title": "Start With Intuition",
                            "detail": "Always ask what problem the formula solves before memorizing symbols.",
                            "color": "#58C4DD",
                        },
                        {
                            "title": "Test Extreme Limits",
                            "detail": "Check what happens when parameters go to 0 or infinity.",
                            "color": "#F7D060",
                        },
                        {
                            "title": "Plug In Simple Numbers",
                            "detail": "Concrete checks catch sign and scaling mistakes immediately.",
                            "color": "#83C167",
                        },
                    ],
                },
            ),
        ],
    )


def _build_softmax_3b1b_preset(
    *, topic: str | None, pal: str
) -> ExplainerStoryboardSpec:
    # Default flagship preset: "softmax_3b1b"
    title = topic or "Softmax & Temperature: From Boltzmann's Physics to Modern AI"
    return ExplainerStoryboardSpec(
        title=title,
        subtitle="One concept per step: history, color-coded equation anatomy, live temperature dynamics & safe numerics",
        brand_label="SOFTMAX",
        output_filename=f"{_slugify(title)}.mp4",
        palette=pal,
        description_summary=(
            "A step-by-step visual concept explainer on Softmax: "
            "its 1868 Boltzmann physics origin, color-coded equation anatomy, live "
            "animated temperature dial, and step-by-step Safe Softmax derivation."
        ),
        key_takeaways=[
            "Softmax descends from Ludwig Boltzmann's 1868 statistical physics distribution.",
            "Exponentiating makes every score positive; dividing by the partition sum enforces sum = 1.",
            "Temperature T is a smooth dial from hard argmax (T -> 0) to uniform randomness (T -> inf).",
            "Subtracting max(z) cancels identically and prevents FP16/FP32 overflow.",
        ],
        x_hashtags=["#Softmax", "#DeepLearning", "#MathExplainer", "#Annolid"],
        extra_pronunciations={"Boltzmann": "Bolts-man", "Bridle": "Bry-dul"},
        characters=[
            HistoricalFigure(
                id="boltzmann",
                name="Ludwig Boltzmann",
                years="1844–1906",
                location="Vienna, Austria",
                role="Statistical Physicist",
                life_hook="Fought skeptical peers to prove invisible atoms obey statistical energy laws — giving AI its Temperature T.",
                color="#58C4DD",
            ),
            HistoricalFigure(
                id="bridle",
                name="John S. Bridle",
                years="1989 NATO Workshop",
                location="Malvern, UK",
                role="Speech & Neural Network Pioneer",
                life_hook="Coined 'Softmax' so neural speech recognizers could output smooth probabilities instead of hard winner-take-all.",
                color="#F7D060",
            ),
        ],
        scenes=[
            StoryboardSceneSpec(
                id="01_hook",
                template="title_hook",
                chapter_title="Why Raw Neural Scores Need Softmax",
                short_tab="Hook",
                eyebrow="STEP 1 · THE PUZZLE",
                accent="cyan",
                concept_goal="Feel why raw unconstrained logits cannot be read directly as probabilities.",
                story_aside=StoryAside(
                    figure_id="bridle",
                    story_kind="origin",
                    anecdote="In 1989 at a NATO workshop in Malvern, John Bridle needed speech classifiers to output smooth probabilities instead of hard winner-take-all — and coined 'Softmax'!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "At the very tip of a classifier or language model, raw scores like two, one, and minus three can be negative, huge, or sum to zero — the exact snag John Bridle faced in 1989 building neural speech recognizers!",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "How do you turn those wild raw scores smoothly into clean probabilities that always add up to one hundred percent?",
                    ),
                ],
                payload={
                    "question": "How do you turn ANY vector of raw scores z = [2.0, 1.0, 0.0] into clean, differentiable probabilities?",
                    "hero_tex": r"p_i \;=\; \frac{e^{z_i / T}}{\sum_{j=1}^{K} e^{z_j / T}}",
                    "subtitle": "Let's define every symbol, trace Boltzmann's physics surprise, and watch Temperature move it live.",
                    "era_note": "A 150-year bridge from 19th-century thermodynamics to Transformer attention.",
                },
            ),
            StoryboardSceneSpec(
                id="02_notation",
                template="equation_notation",
                chapter_title="Every Symbol in Softmax — And Why T Means Temperature",
                short_tab="Notation",
                eyebrow="STEP 2 · NOTATION & PHYSICS ORIGIN",
                accent="amber",
                concept_goal="Define every symbol in Softmax and reveal its 1868 statistical-physics origin right where T enters.",
                story_aside=StoryAside(
                    figure_id="boltzmann",
                    story_kind="eureka",
                    anecdote="In 1868 Vienna, Ludwig Boltzmann wrote this exact exponential ratio for gas molecule energies — giving AI its Temperature symbol $T$!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Before dissecting the algebra, let's define every single symbol — and uncover a surprise straight from 1868 Vienna!",
                        focus=None,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Raw logit score z sub i enters from the network, and output p sub i is the normalized probability assigned to class i.",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "And why is the sharpness dial called T for Temperature? Because Ludwig Boltzmann derived this exact ratio in 1868 for hot and cold gas molecules!",
                        focus="2",
                    ),
                ],
                payload={
                    "equation_name": "SOFTMAX & BOLTZMANN TEMPERATURE",
                    "formula_tex": r"p_i \;=\; \frac{e^{z_i / T}}{\sum_{j=1}^{K} e^{z_j / T}}",
                    "subtitle": r"Every symbol below connects directly to Boltzmann's 1868 distribution $p_i \propto e^{-E_i/(kT)}$.",
                    "notation": [
                        {
                            "symbol_tex": r"p_i",
                            "name": "Class Probability",
                            "meaning": r"Normalized share for class $i$, strictly inside $(0, 1)$ with $\sum_i p_i = 1$.",
                            "domain": "0 < p < 1",
                            "color": "#5CD0B3",
                        },
                        {
                            "symbol_tex": r"z_i",
                            "name": "Raw Logit Score",
                            "meaning": "Unbounded pre-activation score emitted by the final linear layer.",
                            "domain": "z ∈ ℝ",
                            "color": "#83C167",
                        },
                        {
                            "symbol_tex": r"T",
                            "name": "Temperature Dial",
                            "meaning": "Boltzmann's 1868 thermostat: low $T$ freezes on the winner; high $T$ melts toward uniform.",
                            "domain": "T > 0",
                            "color": "#F7D060",
                        },
                        {
                            "symbol_tex": r"K",
                            "name": "Total Classes",
                            "meaning": "Number of competing choices summed inside the denominator partition.",
                            "domain": "K ≥ 2",
                            "color": "#58C4DD",
                        },
                    ],
                },
            ),
            StoryboardSceneSpec(
                id="03_equation_anatomy",
                template="equation_anatomy",
                chapter_title="Breaking Down the Softmax Equation Piece by Piece",
                short_tab="Anatomy",
                eyebrow="STEP 3 · EQUATION ANATOMY",
                accent="green",
                concept_goal="Isolate and understand each of the 4 symbols in Softmax one beat at a time.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Pull Softmax apart into four color-coded roles — starting with the bounded output probability p sub i on the left.",
                        focus="prob_out",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "The numerator e to the z_i guarantees every score becomes strictly positive while amplifying the winner exponentially.",
                        focus="exp_num",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "The denominator sums every class exponential — physicists call it the partition function — normalizing all probabilities to sum to one.",
                        focus="denom",
                    ),
                    StoryboardBeatSpec(
                        "b4",
                        "And dividing logits by Temperature T smoothly tunes confidence from razor-sharp argmax to creative exploration!",
                        focus="temp_t",
                    ),
                ],
                payload={
                    "equation_name": "COLOR-CODED SOFTMAX ANATOMY",
                    "terms": [
                        {
                            "id": "prob_out",
                            "tex": r"p_i",
                            "label": "Class Probability",
                            "intuition": "Clean probability strictly inside (0, 1) — every class gets a fair share summing to 1.",
                            "color": "#5CD0B3",
                            "example": "For z = [2, 1, 0], Cat gets 66.5%, Dog 24.5%, Fox 9.0%.",
                        },
                        {
                            "id": "exp_num",
                            "tex": r"e^{z_i}",
                            "label": "Positive Amplifier",
                            "intuition": r"Maps any real logit $(-\infty, +\infty)$ into strictly positive territory ($> 0$) and boosts larger scores faster.",
                            "color": "#83C167",
                            "example": r"$e^2 = 7.39$, $e^1 = 2.72$, $e^0 = 1.00$ — zero negatives!",
                            "operator_before": "=",
                        },
                        {
                            "id": "denom",
                            "tex": r"/\;\sum_{j=1}^{K} e^{z_j}",
                            "label": "Partition Sum",
                            "intuition": r"Total weight budget across all $K$ competing classes — dividing enforces $\sum_i p_i = 1$.",
                            "color": "#58C4DD",
                            "example": r"$7.39 + 2.72 + 1.00 = 11.11 \Rightarrow 7.39 / 11.11 = 66.5\%$!",
                        },
                        {
                            "id": "temp_t",
                            "tex": r"(z_i \leftarrow z_i / T)",
                            "label": "Temperature Dial",
                            "intuition": "Boltzmann's thermostat: low T freezes onto the top choice; high T melts probabilities toward uniform.",
                            "color": "#F7D060",
                            "example": "T = 0.25 pushes Cat from 66.5% up to 98.2%!",
                            "operator_before": r"\quad",
                        },
                    ],
                },
            ),
            StoryboardSceneSpec(
                id="04_live_temperature",
                template="intuition_visual",
                chapter_title="Watch Temperature T Reshape Probabilities Live",
                short_tab="Live Dial",
                eyebrow="STEP 4 · LIVE VALUETRACKER DYNAMICS",
                accent="amber",
                concept_goal="Experience continuous temperature scaling on fixed logits z = [2.0, 1.0, 0.0].",
                story_aside=StoryAside(
                    figure_id="boltzmann",
                    story_kind="eureka",
                    anecdote="Boltzmann battled skeptical physicists who doubted atoms even existed — yet his temperature law now tunes every modern LLM!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Keep the exact same logits two, one, and zero, and watch our live Temperature dial starting at standard T equals one point zero.",
                        param_target=1.0,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Cool Temperature smoothly down toward zero point two five — Cat surges past ninety-eight percent as Softmax approaches hard argmax!",
                        param_target=0.25,
                        param_frac_start=0.05,
                        param_frac_end=0.82,
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Now heat Temperature all the way up to four point five — the bars melt smoothly toward uniform thirty-three percent each for creative sampling!",
                        param_target=4.5,
                        param_frac_start=0.06,
                        param_frac_end=0.85,
                    ),
                ],
                payload={
                    "mode": "softmax_bars",
                    "prompt": "Fixed raw logits z = [2.0, 1.0, 0.0] — only Temperature T moves!",
                    "param_label": "Temperature T",
                    "param_initial": 1.0,
                    "param_min": 0.2,
                    "param_max": 5.0,
                    "param_fmt": "T = {:.2f}",
                    "logits": [
                        {"label": "Cat (z=2.0)", "value": 2.0, "color": "#83C167"},
                        {"label": "Dog (z=1.0)", "value": 1.0, "color": "#58C4DD"},
                        {"label": "Fox (z=0.0)", "value": 0.0, "color": "#F7D060"},
                    ],
                    "insight_note": "Low T -> confident, deterministic argmax. High T -> high-entropy exploration & distillation dark knowledge.",
                },
            ),
            StoryboardSceneSpec(
                id="05_safe_derivation",
                template="equation_derivation",
                chapter_title="Safe Softmax: Why Subtracting max(z) Saves FP16 Training",
                short_tab="Safe Math",
                eyebrow="STEP 5 · REAL OVERFLOW FAILURE & ALGEBRAIC FIX",
                accent="red",
                concept_goal="Derive the numerical max-shift trick that prevents catastrophic FP16 NaN crashes.",
                story_aside=StoryAside(
                    name="FP16 NaN Crash",
                    years="Mixed-Precision AI",
                    story_kind="failure",
                    anecdote=r"In FP16, max value is $65{,}504$ — so $\exp(12) \approx 162{,}755$ overflows to $\infty/\infty = \mathrm{NaN}$ and wrecks naive LLM training!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Here is a real failure that crashed countless early 16-bit GPU runs: in FP16, e to the twelve already overflows past sixty-five thousand straight to NaN!",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Multiply top and bottom by e to the minus m, where m is the maximum logit — multiplying by one changes nothing mathematically!",
                        focus="1",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Combine exponents: every shifted logit z_i minus m is now less than or equal to zero, so overflow becomes mathematically impossible!",
                        focus="2",
                    ),
                ],
                payload={
                    "steps": [
                        {
                            "title": "Naive Textbook Formula",
                            "tex": r"p_i \;=\; \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}",
                            "accent": "#FC6255",
                            "highlight_note": "Danger: z = [1002, 1001, 1000] -> exp(z) = [inf, inf, inf] -> NaN!",
                        },
                        {
                            "title": "Multiply Top & Bottom by e⁻ᵐ",
                            "reason": "Let m = max(z); factor e⁻ᵐ / e⁻ᵐ = 1",
                            "tex": r"p_i \;=\; \frac{e^{-m}\, e^{z_i}}{e^{-m} \sum_{j=1}^{K} e^{z_j}}",
                            "accent": "#F7D060",
                            "highlight_note": "Shift invariance: adding any constant to every logit cancels identically.",
                        },
                        {
                            "title": "Safe Softmax Identity",
                            "reason": "Combine powers into zᵢ − m ≤ 0",
                            "tex": r"p_i \;=\; \frac{e^{z_i - m}}{\sum_{j=1}^{K} e^{z_j - m}} \qquad (z_i - m \leq 0)",
                            "accent": "#83C167",
                            "highlight_note": "Every exponential lies in (0, 1] and denominator >= 1.0 -> ZERO overflow, ZERO NaN!",
                        },
                    ]
                },
            ),
            StoryboardSceneSpec(
                id="06_summary",
                template="summary_takeaways",
                chapter_title="Softmax Master Reference & 3 Golden Rules",
                short_tab="Summary",
                eyebrow="STEP 6 · MODERN TRIUMPH & TAKEAWAY",
                accent="teal",
                concept_goal="Leave the viewer with one unified mental model and three bug-free coding habits.",
                story_aside=StoryAside(
                    name="FlashAttention",
                    years="2022",
                    location="Stanford",
                    story_kind="triumph",
                    anecdote="Streaming Safe Softmax inside fast GPU SRAM cut Transformer memory from quadratic to linear — unlocking long-context LLMs!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "From Boltzmann's 1868 thermodynamics to 2022 FlashAttention running Safe Softmax inside GPU SRAM, it is one unified idea: shift by the max, exponentiate, and normalize!",
                    )
                ],
                payload={
                    "master_tex": r"p_i(T) \;=\; \frac{e^{(z_i - m)/T}}{\sum_{j=1}^{K} e^{(z_j - m)/T}}, \qquad \frac{\partial \mathcal{L}}{\partial z_i} = p_i - y_i",
                    "golden_rules": [
                        {
                            "title": "Always Subtract max(z)",
                            "detail": "Prevents FP16/FP32 overflow and 0/0 underflow with zero mathematical change.",
                            "color": "#83C167",
                        },
                        {
                            "title": "Feed Raw Logits to CrossEntropyLoss",
                            "detail": "Never pass pre-softmaxed probabilities; let PyTorch fuse LogSumExp cleanly.",
                            "color": "#58C4DD",
                        },
                        {
                            "title": "Mask Invalid Tokens With -inf",
                            "detail": r"$e^{-\infty} = 0.0$ drops padded positions cleanly; masking with $0$ leaves $e^0 = 1.0$!",
                            "color": "#F7D060",
                        },
                    ],
                },
            ),
        ],
    )


def build_explainer_preset(
    preset: str = "softmax_3b1b",
    *,
    topic: str | None = None,
    palette: str = "3b1b_classic",
) -> ExplainerStoryboardSpec:
    """Build a complete, ready-to-preview 3Blue1Brown + Andrew Ng explainer storyboard."""
    key = str(preset or "softmax_3b1b").strip().lower()
    pal = palette if palette in SUPPORTED_EXPLAINER_PALETTES else "3b1b_classic"
    builders = {
        "linear_transform": _build_linear_transform_preset,
        "gradient_descent": _build_gradient_descent_preset,
        "concept_starter": _build_concept_starter_preset,
    }
    builder = builders.get(key, _build_softmax_3b1b_preset)
    return builder(topic=topic, pal=pal)


__all__ = [
    "build_explainer_preset",
    "list_explainer_presets",
]
