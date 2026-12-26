# Recovering standardized class scores after one recurring measurement error

[Estimator](profiles.py) · [Synthetic channels](channels.py) · [Controls](controls.py) · [Executable checks](../tests/test_profile_theory.py)

An independent synthetic example below separates top-1 accuracy by true class, including when the clean classifier sometimes makes mistakes. The example uses no benchmark rows, fitted benchmark parameters or evaluation labels. Its probabilities are mathematical consequences of a specified distribution. They are **not estimates of performance on a real classification task**.

## 1. What information the predictor receives

Write $d\ge3$ for the number of classes. Applying `standardize` to a nonconstant vector of logits preserves their ranking and produces

$$
z\in\mathcal S=\{v\in\mathbb R^d:\ \mathbf 1^\top v=0,\ \|v\|_2^2=d\}.
$$

The variance uses divisor $d$. Both equalities must hold **before** the measurement error. Recentering the measured vector would erase the first piece of information. An upstream change in the image, followed by ordinary inference and standardization, need not leave any detectable trace in either moment.

A single event produces $x_0=z+t b_i$. The unnormalized response $b_i$ has sum $s_i=\mathbf 1^\top b_i\ne0$. Let

$$
r_i=b_i/s_i,\qquad a=t s_i,\qquad x_0=z+a r_i.
$$

Directions $r_i$ are distinct after normalization. An event can have either sign. For the generated templates, $b_i=e_i+\alpha_i e_{j(i)}$, with $j(i)\ne i$ and $0.1\le\alpha_i\le0.45$. Here $e_i$ denotes a coordinate vector. A single event affects two scores.

Once the dictionary is learned, `shell` reconstructs $a=\mathbf 1^\top x_0$ and considers $u_j=x_0-a r_j$ for every retained row. All candidates have sum zero. Its score is

$$
D_j=\left|\|u_j\|_2^2-d\right|
=\left|\|x_0\|_2^2-d+a(a\|r_j\|_2^2-2x_0^\top r_j)\right|.
$$

It outputs the minimizing candidate when $|a|>0.1$ and passes through the measurement otherwise. With an empty dictionary it passes through every row. Each candidate is a linear function of the measurement. The selection rule is nonlinear. The dense implementation takes $O(md)$ operations per query and stores $O(md)$ numbers for $m$ directions. The fit allocates a dense $d\times d$ accumulator. Sparsity of the simulated responses does not automatically reduce these costs.

## 2. When paired calibration learns the dictionary

**Exact calibration.** Scale each $b_i$ to have its unique largest absolute component at index $i$ and $(b_i)_i=1$. At most one response is allowed per peak index. Assume all retained nonzero training differences are exact multiples $t_\ell b_i$, every required profile is seen with $|t_\ell|>0.25$, every nonzero component has magnitude at least the cutoff $c=0.025$, and $|s_i|>0.05$. Then `learn` recovers the required normalized rows exactly in real arithmetic.

Indeed, the signed peak is $t_\ell$. The accumulator row is $b_i\sum_\ell t_\ell^2$ over retained pairs. Its diagonal is the same positive sum of squares. Thresholding preserves the support and the total passes the filter. Normalizing the row sum gives $r_i$. Mixed signs cannot cancel the response. This is a one-predictor least-squares slope against the measured peak, followed by thresholding and normalization. With noisy peaks this slope can be biased.

For independent uniform indices among $d$ profiles with all pairs above the cutoff, the probability of missing any profile in $n$ pairs is at most $d(1-1/d)^n$. The probability that an independent new event uses an unseen profile is exactly $(1-1/d)^n$. The latter bounds the unconditional probability of a reconstruction failure under the exact single-event conditions of Section 3. Seeing every row is sufficient and can be unnecessarily demanding.

**Noisy calibration.** Suppose each retained difference is $t b_i+v$, $|t|\ge t_0$, $\|v\|_\infty\le\nu<t_0$. Require $t_0-\nu>0.25$ and $t_0(1-\max_{k\ne i}|(b_i)_k|)>2\nu$. These inequalities preserve the peak and the gate. If clean pairs are also included, require their peaks to be at most $0.25$. For any coordinate $k$,

$$
\left|\frac{t(b_i)_k+v_k}{t+v_i}-(b_i)_k\right|
\le\frac{\nu(1+|(b_i)_k|)}{t_0-\nu}\le \delta,\qquad
\delta=\frac{2\nu}{t_0-\nu}.
$$

Before thresholding, division by the accumulated diagonal gives a weighted mean of these ratios with nonnegative squared-peak weights. If $\delta<c$ and all nonzero magnitudes exceed $c+\delta$, thresholding recovers the support. For support size $p_i$ and $|s_i|-p_i\delta>0.05$, row normalization then gives

$$
\|\widehat r_i-r_i\|_2
\le \frac{\sqrt{p_i}\delta+p_i\delta\|r_i\|_2}{|s_i|-p_i\delta}.
$$

This follows by bounding the Euclidean perturbation of the unnormalized row by $\sqrt{p_i}\delta$ and its sum perturbation by $p_i\delta$.

For example, consider the final binary16 rounding of `single` alone, with an exactly standardized reference and exact subsequent arithmetic. Under round-to-nearest with gradual underflow and $d\le101$, $|z_k|\le\sqrt{d-1}$ by centering and Cauchy–Schwarz. With $1\le |t|\le9$ the componentwise rounding error is bounded by

$$
\nu=2^{-11}(\sqrt{d-1}+9)+2^{-25}<0.0093.
$$

Thus $\delta<0.019$ for $t_0=1$, and the generated two-coordinate supports are recovered whenever observed. The error in the row sum is at most $2^{-11}(d+9\cdot1.45)+d\,2^{-25}<0.056$ because $\|z\|_1\le d$. This keeps a clean row below the gate and a single event above it. Correct support and gating alone give no guarantee of the correct profile choice. The original development note gave the example up to 100 classes. The same inequalities cover 101 classes since $19/2048+2^{-25}<0.0093$ and $114.05/2048+101\cdot 2^{-25}<0.056$. These bounds isolate binary16 rounding. They omit errors in the creation of the reference, training reductions and binary64 arithmetic.

## 3. Identifiability and the exceptional set

**Theorem 1.** Suppose the true row is among the retained distinct directions, the moments are exact, and $|a|>0.1$. For a fixed $z$ and event index $i$, the method uniquely recovers $z$ except possibly at one nonzero amplitude per other direction. In particular the recovery probability is one if the conditional law of $a$ given $z,i$ and the fitted bank is atomless and clears the gate almost surely. The clean vector itself can have a discrete distribution.

**Proof.** For $j\ne i$ let $h_j=r_i-r_j\ne0$. The true candidate has score zero. Every other score is

$$
D_j=\left|2a z^\top h_j+a^2\|h_j\|_2^2\right|
=|a|\|h_j\|_2^2|a-a_j^*|,
\qquad a_j^*=-\frac{2 z^\top h_j}{\|h_j\|_2^2}.
$$

There are finitely many rivals. Their union of exceptional values has probability zero under the stated law. Alternatively, for fixed $i,a\ne0$ and bank, the exceptional set of clean vectors is contained in finitely many proper hyperplane sections of $\mathcal S$. It has surface measure zero since $h_j$ is a nonzero centered vector and $d\ge3$. A conditional density on the sphere therefore also suffices. At $a=0$ every inverse returns $z$. A nonzero event below the gate is passed through. ∎

The claim for a continuous amplitude concerns the real-valued distribution before quantization. Pseudorandom finite-precision draws, rounding onto a grid, and the total error of two events are outside that argument.

**Failure at an exceptional amplitude can be unavoidable.** In the five-class example of Section 5, $z_1+(5/2)b_2=z_2+(5/2)b_1$. Both explanations have the two prescribed moments and the same observed sum. Their true classes differ. Even an exact dictionary and arbitrary computation cannot always disambiguate them. For two unrestricted events a nonzero error can also have zero sum, making the gate pass the corrupted row through.

## 4. A deterministic perturbation bound

Consider $x=z+a r_i+e$, $\|e\|_2\le\varepsilon$. Errors relative to exact standardization can be included in $e$. Let the computed amplitude $\widehat a$ have $|\widehat a-a|\le q$. Exact summation gives $q\le\sqrt d\,\varepsilon$, often much looser than a direct bound on the sum. Require $|a|-q>0.1$ to force application of the correction. Match each learned row to its ideal counterpart with $\|\widehat r_j-r_j\|_2\le\gamma_j$. Set

$$
w_j=z+a(r_i-r_j),\qquad
E_j=\varepsilon+|a|\gamma_j+q\|\widehat r_j\|_2,\qquad
B_j=(2\|w_j\|_2+E_j)E_j+\tau_j.
$$

Here $\tau_j$ bounds the absolute error of the evaluated score relative to $\left|\|x-\widehat a\,\widehat r_j\|_2^2-d\right|$. It is zero for exact real arithmetic. Include any separate rounding of the output vector in its reconstruction bound.

**Theorem 2.** If the true direction is represented and every $j\ne i$ satisfies

$$
|a|\|r_i-r_j\|_2^2|a-a_j^*|>B_i+B_j,
$$

then the fitted selector chooses $i$ and $\|x-\widehat a\,\widehat r_i-z\|_2\le E_i$. The clean top-1 class is preserved if its logit gap exceeds $\sqrt2 E_i$.

**Proof.** The candidate perturbation is $e+a(r_j-\widehat r_j)+(a-\widehat a)\widehat r_j$, of norm at most $E_j$. The change in its squared norm is bounded by $(2\|w_j\|_2+E_j)E_j$. Taking absolute values is 1-Lipschitz. Thus the computed true score is at most $B_i$ and a rival's is at least $D_j-B_j$. The gap assumption separates them. For any two classes, the perturbation in their contrast is bounded by $\|e_k-e_l\|_2 E_i=\sqrt2 E_i$ using coordinate vectors $e_k,e_l$. ∎

**A check using only the measured row and assumed bounds.** Replace $|a|$ in $E_j$ by $|\widehat a|+q$, giving $\bar E_j$. A true candidate must have computed score at most $(2\sqrt d+\bar E_j)\bar E_j+\tau_j$. Keep all candidates meeting this threshold. If only one remains, it is the true one under the assumptions. Even with several candidates, a shared winner whose gap in every retained candidate exceeds $\sqrt2\bar E_j$ identifies the clean winner. This is an optional diagnostic. The implemented selector always takes the minimum above its gate and does not provide verified floating-point bounds or abstention.

**A probability bound.** Conditional on $z,i$ and a complete bank, suppose $|a|\ge a_0>0.1+q$, the conditional density of $a$ is bounded by $L$, and $B_j\le B$ uniformly over the allowed perturbations and amplitudes. By Theorem 2 a wrong selection requires $|a-a_j^*|\le 2B/(a_0\|r_i-r_j\|_2^2)$ for some rival. Integrating over the union of intervals gives the upper bound

$$
\min\left(1,\frac{4LB}{a_0}\sum_{j\ne i}\|r_i-r_j\|_2^{-2}\right).
$$

A bound on top-1 disagreement must also account for uncovered directions, failed gates and small clean margins. The bound can be vacuous for many close profiles. The measurement law and dictionary determine the concentration near the exceptional amplitudes.

## 5. A strict separation in true-label accuracy

The following construction uses a fixed admissible pattern of secondary responses. Equal secondary coefficients and the discrete amplitude law are deliberate choices. It is an existence example, with no claim that a randomly generated dictionary will have these exact coefficients.

Let $d=5$ and use one-based indices. Independently sample a class $C$ and a fault index $I$ uniformly from $\{1,\ldots,5\}$, and $t$ uniformly from $\{-4,-2,2,4\}$. Define

$$
g=5/2,\qquad z_c=g e_c-\tfrac12\mathbf 1,\qquad
b_i=e_i+\tfrac14e_{j(i)},\qquad (j(1),\ldots,j(5))=(3,3,4,5,3).
$$

The observation is $X=z_C+t b_I$. Each $z_c$ has sum zero, squared norm five and unique winner $c$. The ground-truth label is initially $Y=C$. Five calibration pairs $(z_i+3b_i,z_i)$ suffice to learn $r_i=(4/5)b_i$. No calibration amplitude occurs at evaluation. Both sets of observations are exactly representable in binary16. All evaluation probabilities below are counts over the 100 equiprobable latent triples.

| Classifier | Accuracy on $Y=C$ | Accuracy with 20% symmetric label noise |
|---|---:|---:|
| Two-moment profile selection | 100% | 80% |
| Gaussian selection with the same profiles, any positive shrinkage up to one | 75% | 61.25% |
| Any affine multiclass scores on $X$ with fixed priority for ties | at most 95% | at most 76.25% |
| Same profiles with any common strictly decreasing symmetric marginal density, independent across coordinates | at most 91% | at most 73.25% |

### 5.1. Exact recovery and the Gaussian control

For true index $i$ and alternate inverse $k\ne i$, the candidate is $z_c+t(b_i-b_k)$. Its *signed* squared-norm excess is

$$
\Delta_k=t^2\|b_i-b_k\|_2^2+5t\big((b_i)_c-(b_k)_c\big).
$$

The profile rule minimizes $|\Delta_k|$ including $\Delta_i=0$. The Gaussian control in `profiles.py` uses the same $a$ and bank. It minimizes squared Mahalanobis distance of the inverse to the calibration mean, up to a common additive constant. The balanced clean calibration has mean zero and covariance $\frac54(I-\mathbf1\mathbf1^\top/5)$ with divisor five. Shrinking toward the identity makes the metric positive definite and still scalar on the centered subspace. Every inverse is centered. Hence for **every** $0<\lambda\le1$ this control minimizes $\Delta_k$ itself. This is the specified single Gaussian model. A mixture prior with a component per clean class is a different comparator.

For $i\ne k$ the squared distance between responses is $13/8$, $2$ or $17/8$. The wiring contains no reciprocal pair. If one primary is the other's secondary, the distance is $13/8$. For $|t|=4$, $\Delta_k\ge16(13/8)-20=6$. For $|t|=2$, if neither index is $c$, the coordinate difference has magnitude at most $1/4$, so $\Delta_k\ge4$. If exactly one is $c$, the absolute difference is $1$ or $3/4$. The smaller difference implies squared distance $13/8$. With a negative linear term this gives $\Delta_k\le-1$ in both cases. With a positive linear term the excess is positive.

Every wrong inverse therefore has absolute excess at least one, proving exact recovery. Negative excess occurs precisely for $t=2,\ i\ne c,\ k=c$ or $t=-2,\ i=c,\ k\ne c$. In both cases the selected wrong candidate has value at most $1/2$ in coordinate $c$ and at least $1$ in the other primary coordinate. All minimizing ties in the second case give a wrong class. The Gaussian rule makes $20+5=25$ errors. It prefers a candidate closer to the population center even though the clean scores have a fixed nonzero norm.

### 5.2. Every affine classifier on the measured scores

The winning region of each label for affine scores with a fixed tie priority is convex, being an intersection of open or closed halfspaces. This includes any affine reconstruction followed by an affine head. The argument allows arbitrary coefficients, intercepts and training procedures.

Use the three indices $G=\{1,2,5\}$ with the same secondary coordinate. For any fixed $t>g$ let $X_{ij}=z_i+t b_j$ for $i,j\in G$. For each distinct pair,

$$
X_{ij}=(1-g/t)X_{jj}+(g/t)X_{ji}.
$$

If $X_{jj}$ and $X_{ji}$ are correctly classified as $j$, the intervening $X_{ij}$ is wrong. The symmetric argument interchanges $i,j$. Let $D$ be the number of incorrect diagonal points among the three. Each unordered pair with at least one correct diagonal forces at least one error on its two off-diagonal points. These off-diagonal sets are disjoint, giving at least $D+3-\binom D2\ge3$ errors.

For $t=-u$ with $u>g$ the relation becomes

$$
X_{ii}=(1-g/u)X_{ji}+(g/u)X_{jj}.
$$

Whenever both diagonals are correct, both off-diagonals must be wrong. This forces at least $D+2\binom{3-D}{2}\ge2$ errors. Taking $t=4,-4$ proves at least five errors among the 100 atoms. This restriction does not cover affine rules on learned nonlinear features or arbitrary tie-breaking functions of the input.

### 5.3. A matched heavy-tailed likelihood also has unavoidable errors

Consider a selector over the same inverses minimizing $\sum_l f(|u_l|)$ for a common strictly increasing function $f$. This includes the `student` control for every positive scale. For $c,i\in G$, $c\ne i$ and $t=2$, the inverse $k=c$ has descending absolute coordinates $(1.5,0.5,0.5,0.5,0)$ and is wrong. This list is componentwise no larger than the clean list $(2,0.5,0.5,0.5,0.5)$ with some strict inequalities. For $k\notin\{c,i\}$, coordinate $k$ has magnitude at least $2$, coordinates $c,i$ have magnitudes at least $1$, and at most one coordinate can be zero. All nonzero values are multiples of $1/2$. Thus the wrong candidate strictly beats every other inverse on all six such atoms.

When $t=-2$ and $i=c\in G$, any $k\in G\setminus\{c\}$ produces the same preferred absolute list. The correct inverse cannot minimize cost. Every other inverse has the class error proved in Section 5.1. These three further errors give the stated bound. This argument leaves open controls with dependent coordinates, nonmonotone radial likelihoods and general nonlinear estimators.

### 5.4. The clean classifier can itself make mistakes

Keep the score process fixed. Given $C$, independently set $Y=C$ with probability $1-\eta$ and draw $Y$ uniformly from the other four classes otherwise. Any prediction based only on the observation and the fixed training procedure has

$$
\Pr(\widehat Y=Y)=\eta/4+(1-5\eta/4)\Pr(\widehat Y=C).
$$

The ordering is strict against the three comparison families whenever $0\le\eta<4/5$. The table uses $\eta=1/5$. At $\eta=4/5$ the label carries no information about $C$. Larger values reverse the ranking. The method restores the clean decision in this construction. It cannot exceed the clean classifier's accuracy here. Without a relation between the clean decision and the target, restoring a label can introduce an error.

### 5.5. Continuous amplitudes before rounding

Keep this deterministic dictionary and replace the discrete amplitude by the uniform law on $[-9,-1]\cup[1,9]$, as in the ideal `single` channel. Theorem 1 yields perfect recovery almost surely. The affine proof applies pointwise at all $|t|>g$. Its error lower bound becomes $(9-g)(3+2)/(16\cdot25)=13/160$.

There is also a positive measure set of Gaussian mistakes. For $5/3<|t|<30/13$ the negative-excess cases of Section 5.1 still have negative excess. Indeed their positive root in $|t|$ is at least $\min(5/(17/8),(15/4)/(13/8))=30/13$. A rival involving neither true class index has positive excess since $|t|(13/8)>5/4$. In the negative-excess cases the rival primary now exceeds the true coordinate by at least $3|t|/2-5/2>0$. Combining positive and negative signs gives error at least $(30/13-5/3)/16=25/624$. These inequalities do not imply the same bounds after rounding onto a finite grid.

## 6. Related work and a defensible scope for the contribution

- **Standardization.** [Ba, Kiros and Hinton, Layer Normalization (2016)](https://arxiv.org/abs/1607.06450) normalize across units of one example. [Sun et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Sun_Logit_Standardization_in_Knowledge_Distillation_CVPR_2024_paper.pdf) apply logit standardization in distillation. Exact centering and fixed norm here require the specified divisor and no stabilizing variance offset or learned affine transformation after normalization.
- **Fault direction and reconstruction.** [Dunia and Qin (1998)](https://doi.org/10.1016/S0098-1354(97)00277-9) reconstruct observations along fault directions using PCA geometry. [Alcalá and Qin (2009)](https://www.sciencedirect.com/science/article/pii/S0005109809001277) use reconstruction-based contributions in process monitoring. Directional reconstruction and comparing reconstructed statistics are established ideas. Here amplitude is eliminated by an exact linear constraint and the clean vectors satisfy a second, nonlinear constraint.
- **Moment inversion.** [Goldman and Yomdin (2018)](https://arxiv.org/abs/1803.09243) study the recovery of spike locations and weights from power moments and instability near collisions. Our unknown is a whole observed vector with a single additive disturbance from a finite dictionary. We use its individual coordinates in addition to two known clean moments. A claim of recovering an arbitrary vector from two moments would be false. With coordinate responses alone, the correct changed entry satisfies $x_i=(\|x\|^2-d+a^2)/(2a)$ whenever $a\ne0$, which follows immediately by expanding a square.
- **Neural output errors.** [Zhao et al., FT-CNN (2020)](https://arxiv.org/abs/2003.12203) use algorithm-based checks for convolutional inference. [Jung et al., Maintaining Sanity (2024)](https://mpslab-asu.github.io/publications/papers/Hwisoo2024DAC.pdf) use added checks to detect, locate and correct faults including layer outputs. [Guan et al., Strix (2026), p. 5](https://arxiv.org/pdf/2604.10484#page=5) explicitly check zero sum at the non-affine output of LayerNorm. The zero-sum consistency check itself has direct precedent.

A narrow contribution worth testing is the combination of paired estimation of recurring multi-coordinate directions, recovery of signed amplitude from standardized logits, and selection by the remaining row moment. The analysis above characterizes ambiguous amplitudes, perturbation tolerance and a strict accuracy separation against specified decision families. This targeted literature check does not establish priority. A separate comparison with a known dictionary or with the nearest standardized training vector could measure how much the learned directions and the moment model each contribute. In the discrete example a method knowing all five clean vectors can also achieve perfect accuracy.

The assumptions impose strong structure. If standardization can be designed at the source, explicit redundancy, retransmission or passing the winning label alone may be cheaper depending on what the receiver needs. A deployment claim requires a documented post-standardization channel, evidence of stable response patterns on unseen events, and accounting for available information, storage and latency. Synthetic events added to real logits establish performance only under the simulated channel.

## 7. Reproduction

Run from the repository root with the project's numerical dependencies.

~~~powershell
uv run --frozen python -B -m unittest discover -s tests -p test_profile_theory.py -v
~~~

The tests enumerate the finite example, check its geometry, compare both implemented selectors, exhibit the collision, and exercise the perturbation bound with synthetic data. They do not download data, consult evaluation archives or train a benchmark model.
