#let course-code = "HAI927I"
#let course-title = "Projet Image"
#let document-type = "Compte-rendu de projet"
#let school-level = "Master 2"




#let university-name = "Université de Montpellier"
#let college-name = "Faculté des sciences"
#let school-year = "2026 - 2027"




#let author-name = "Groupe 5"
#let page-number = context counter(page).get().at(0)




#let document-title = "Compte-rendu 5 : Entraînement de notre chiffreur latent"




#let basic-space = v(0.25in)
#let double-space = v(0.5in)





#let academic-header = [
	#grid(
		columns: 2,
		rows: 1,
		gutter: 0in,

		grid.cell(
			align: top + left,
			rect(
				width: 100%,
				height: 80%,
				stroke: 0pt
			)[
				#strong[#course-code - #course-title]\
				#emph[#document-type]\
				#school-level
			]
		),

		grid.cell(
			align: top + right,
			rect(
				width: 100%,
				height: 80%,
				stroke: 0pt
			)[
				#strong[#university-name]\
				#emph[#college-name]\
				#school-year
			]
		)
	)

	#v(0%, weak: true)
	#line(
		stroke: black + 1pt,
		length: 100%
	)
]




#let academic-footer = [
		#grid(
		columns: 2,
		rows: 1,
		gutter: 0in,

		grid.cell(
			align: bottom + left,
			rect(
				width: 100%,
				height: 0.5in,
				stroke: 0pt
			)[
				#emph[#author-name]
			]
		),

		grid.cell(
			align: bottom + right,
			rect(
				width: 100%,
				height: 0.5in,
				stroke: 0pt
			)[
				#strong[#page-number]
			]
		)
	)
]




#set text(
	size: 14pt,
	font: "Crimson Pro",
	lang: "fr"
)




#set page(
	width: 21cm,
	height:29.7cm,
	margin: (top: 1.5in, bottom: 1in, x:1in),
	header-ascent: 0.25in,
	header: academic-header,
	footer-descent: 0.25in,
	footer: academic-footer
)




// Figures : légendes, tableaux et bibliographie en plus petit que le texte courant
#show figure.caption: set text(size: 11pt)
#show table: set text(size: 11pt)
#show bibliography: set text(size: 11pt)
#set par(justify: true)

// Libellés de colonnes au-dessus d'une grille d'images
#let entetes(..noms) = {
	grid(
		columns: (1fr,) * noms.pos().len(),
		align: center,
		..noms.pos().map(n => text(size: 9pt, n)),
	)
	v(-0.5em)
}




#double-space
#align(center)[
	#heading(
		level: 1,
		outlined: false,
		[#document-title]
	)
]
#double-space




// ---------------- Introduction Begin --------------------
#heading(
	level: 2,
	outlined: false,
	"Introduction"
)
Nous avons réécrit en PyTorch le chiffreur latent de _RiDDLE_ @riddle-article. Plusieurs entraînements courts (2 000 itérations, un changement à la fois) nous ont permis de trouver un réglage satisfaisant, puis nous avons lancé avec ce réglage un *entraînement long* de 10 000 itérations : `long1`. Ce compte-rendu présente `long1` (paramètres, évaluation, chiffrement de visages et de nos photos, limites) et le compare au modèle publié par les auteurs de _RiDDLE_.
#double-space

#show outline.entry: set text(fill: rgb(0, 0, 255))
#show outline.entry.where(
	level: 1
): set text(weight: "bold")
#outline(
	title: "Table des matières",
	depth: 1,
)

#set heading(
	numbering: "1.",
)
#show bibliography: set heading(numbering: none)
#pagebreak()



// ---------------- Document Begin --------------------

= Modèle et paramètres retenus
Un visage est inversé par e4e @e4e en un code latent $w$ de StyleGAN2 @stylegan2. Notre chiffreur $E$ (transformer de 9,7 M de paramètres, seul réseau entraîné) le mélange avec une clé $p$ : $w_e = E(w, p)$ chiffre, $w_d = E(w_e, p)$ déchiffre, et $w_q = E(w_e, q)$ est le déchiffrement avec une mauvaise clé $q$. On veut un chiffré $X_e$ *non reconnu*, un déchiffré $X_d$ *reconnu*, et un $X_q$ *non reconnu mais réaliste*. Avec $f$ l'embedding ArcFace @arcface de l'original :

#text(size: 11pt)[
$ cal(L) = & underbrace(overline(max(0, cos(f, f_e))), "dé-identification") + 2 dot underbrace(overline(max(m, cos(f, f_q)) + max(m, cos(f_d, f_q))) / 2, "mauvaise clé (marge" m = 0.2")") + 0.5 dot underbrace(overline(cos(f_k, f_l)), "diversité") \
  & + 3 dot underbrace((1 - cos(f, f_d)), "réversibilité") + underbrace(0.05 cal(L)_"L1" + cal(L)_"LPIPS" + 0.01 cal(L)_"latent", "ancrage de" e "et" d "sur l'original") \
  & + underbrace(cal(L)_"dom" + cal(L)_"pixels", "domaine de StyleGAN2") + underbrace("LPIPS"(X_q, "sg"(X_e)) + 0.03 norm(w_q - "sg"(w_e)), "ancrage des mauvaises clés sur le chiffré") $
]

Les termes de dé-identification, de diversité, de réversibilité et d'ancrage viennent de _RiDDLE_. Nous avons ajouté une perte « mauvaise clé » explicite et ancré les mauvais déchiffrements sur le *chiffré*, qui est déjà un visage réaliste et anonyme, et non plus sur l'original, ce qui laissait fuir l'identité. Des pertes de domaine et de pixels les gardent dans le domaine de StyleGAN2 (@tab-params).

#figure(
	text(size: 10pt, table(
		columns: (auto, auto, 1fr),
		align: (left, center, left),
		table.header([*Paramètre*], [*Valeur*], [*Remarque*]),
		[Départ], [chiffreur pré-entraîné], [20 000 it. avec les seules pertes de _RiDDLE_],
		[Itérations, batch, optimiseur], [10 000, 4, Ranger $5 dot 10^(-4)$], [≈ 5 h sur une RTX 5060],
		[Réseau d'identité], [ArcFace], [FaceNet ne sert qu'à l'évaluation],
		[$lambda_"wrong"$], [0 → 2], [montée sur les 1 000 premières itérations],
		[$lambda_"rec"$, $lambda_"div"$], [3, 0.5], [réglés par les essais courts],
		[Données], [FFHQ inversé (e4e)], [68 000 visages d'entraînement, 2 000 de validation],
	)),
	caption: [Paramètres de `long1`.]
) <tab-params>

#pagebreak()

= Entraînement et évaluation
L'entraînement s'est déroulé sans divergence (@fig-courbes). La réversibilité reste vers 0,91, la mauvaise clé descend de 0,37 à 0,18 et le chiffré reste méconnaissable. En revanche, deux chiffrés d'une même personne se ressemblent de plus en plus (0,44 → 0,53).

#figure(
	placement: none,
	kind: image,
	image("image/long1_courbes.png", width: 62%),
	caption: [Similarités ArcFace sur 64 visages de validation. Au-dessus du seuil : « même personne ».]
) <fig-courbes>

Chaque checkpoint est évalué sur *256 visages × 25 paires de clés* avec ArcFace et FaceNet @facenet. Le @tab-eval montre que la réversibilité et la sécurité s'améliorent jusqu'à 10 000 itérations, alors que le réalisme des mauvaises clés et la diversité se dégradent. *Nous retenons le checkpoint à 10 000 itérations.*

#figure(
	text(size: 9pt, table(
		columns: (1fr,) + (auto,) * 5,
		align: (left,) + (center,) * 5,
		table.header([*Mesure (ArcFace)*], [*2 k*], [*4 k*], [*6 k*], [*8 k*], [*10 k*]),
		[Original / déchiffré ↑], [0,905], [0,901], [0,907], [0,913], [*0,917*],
		[Original / mauvaise clé ↓], [0,20], [0,25], [0,21], [0,23], [*0,15*],
		[Clés qui fuient ↓], [4 %], [8 %], [8 %], [12 %], [*0 %*],
		[Même personne, deux clés ↓], [*0,46*], [0,54], [0,59], [0,61], [0,61],
		[Mauvaises clés peu réalistes ↓], [48 %], [*44 %*], [46 %], [51 %], [60 %],
	)),
	caption: [`long1` par checkpoint (256 visages × 25 clés). « Clés qui fuient » : part des 25 mauvaises clés dont la similarité moyenne dépasse le seuil (0,445). « Peu réalistes » : sous le 5#super[e] centile du discriminateur de StyleGAN2 sur de vraies images.]
) <tab-eval>

*Comparaison avec RiDDLE* (@tab-riddle, modèle des auteurs, 90 000 itérations, évalué sur 512 visages × 5 clés : les moyennes sont comparables).

#figure(
	text(size: 9.5pt, table(
		columns: 3,
		align: (left, center, center),
		table.header([*Mesure (ArcFace, sauf mention)*], [*RiDDLE*], [*`long1` 10 k*]),
		[Original / chiffré ↓], [0,07], [*−0,04*],
		[Original / déchiffré ↑ (ArcFace / FaceNet)], [0,907 / 0,933], [*0,917 / 0,935*],
		[Original / mauvaise clé ↓], [0,23], [*0,15*],
		[Mauvaises clés non reconnues ↑ (ArcFace / FaceNet)], [82,6 % / 95,9 %], [*99,2 % / 99,9 %*],
		[Même personne, deux clés ↓], [*0,22*], [0,61],
		[Deux personnes, même clé ↓], [0,52], [*0,30*],
		[LPIPS original / chiffré, déchiffré ↓], [*0,149, 0,100*], [0,176, 0,116],
		[LPIPS original / mauvaise clé], [*0,159*], [0,212],
		[Itérations], [90 000], [*30 000*],
	)),
	caption: [`long1` face au modèle des auteurs. En gras, le meilleur des deux. Pour `long1`, les itérations comptent aussi le pré-entraînement.]
) <tab-riddle>

- *Mieux que RiDDLE* : la sécurité (une mauvaise clé fuit beaucoup moins) et la dé-identification, avec trois fois moins d'itérations.
- *Aussi bien* : la réversibilité (égalité selon FaceNet).
- *Moins bien* : la diversité (deux clés donnent presque la même personne) et la qualité d'image, surtout pour les mauvaises clés.

#pagebreak()

= Chiffrement et déchiffrement
Sur des visages de validation (@fig-validation), les chiffrés sont d'autres personnes avec la même pose et le même décor, les déchiffrés redonnent la personne (0,90 à 0,94), et les mauvaises clés donnent d'autres visages, non reconnus (0,06 à 0,27).

#figure(
	placement: none,
	kind: image,
	block(width: 50%)[
		#entetes[Original][Clé 1][Clé 2][Déchiffré][Mauv. clé]
		#image("image/long1_validation.png", width: 100%)
	],
	caption: [`long1` sur cinq visages de validation jamais vus à l'entraînement : original, chiffrés avec deux clés, déchiffré, mauvaise clé.]
) <fig-validation>

Sur nos photos (@fig-photos, clé 1234, mauvaise clé 999), aucun chiffré n'est reconnu, tous les déchiffrés le sont, et aucune mauvaise clé ne redonne la personne. `long1` fait mieux que _RiDDLE_ soumis au même test (@tab-photos).

#figure(
	placement: none,
	kind: image,
	block(width: 62%)[
		#entetes[Photo][Inversion e4e][Chiffré][Déchiffré][Mauvaise clé]
		#image("image/long1_nos_photos.png", width: 100%)
	],
	caption: [Nos photos chiffrées et déchiffrées par `long1`.]
) <fig-photos>

#figure(
	table(
		columns: 4,
		align: (left, center, center, center),
		table.header([*Modèle*], [*Chiffré ↓*], [*Déchiffré ↑*], [*Mauvaise clé ↓*]),
		[RiDDLE], [−0,05 / 0,17 / −0,10], [0,69 / 0,82 / 0,72], [0,33 / 0,18 / 0,20],
		[`long1`], [−0,21 / −0,08 / −0,08], [*0,76 / 0,84 / 0,73*], [*0,17 / 0,10 / 0,13*],
	),
	caption: [Similarité ArcFace avec la photo, pour nos trois photos (seuil 0,434).]
) <tab-photos>

#pagebreak()

= Limites
- *Caricatures.* Les mauvais déchiffrements ont des traits exagérés : sourcils épais, yeux fondus, nez et lèvres déformés (@fig-caricatures). Le défaut empire avec les itérations (de 44-48 % à 60 % de visages peu réalistes), et ceux de _RiDDLE_ sont plus naturels.
- *Diversité.* Avec deux clés différentes, les chiffrés d'une même personne sont reconnus comme la même personne dans 80 % des cas, contre 17 % pour _RiDDLE_. Ils sont anonymes, mais *reliables entre eux*.
- *Fuite selon la clé.* Elle varie d'un checkpoint à l'autre : 0 % à 10 000 itérations n'est pas une garantie pour toutes les clés.

#figure(
	placement: none,
	kind: image,
	block(width: 72%)[
		#entetes[Original][2 k][4 k][6 k][8 k][10 k]
		#image("image/long1_caricatures.png", width: 100%)
	],
	caption: [Mêmes visages déchiffrés avec la *même mauvaise clé* par les checkpoints successifs de `long1`.]
) <fig-caricatures>

#pagebreak()

= Conclusion
Face à _RiDDLE_, `long1` fait *mieux en sécurité*, *aussi bien en réversibilité*, avec trois fois moins d'itérations, mais *moins bien en diversité et en qualité des mauvaises clés*. Prolonger l'entraînement aggraverait ces deux défauts. Les pistes suivantes sont une marge plus haute sur la perte « mauvaise clé » et une perte de diversité avec marge.

#bibliography("bibliography/anonymisation-bib.yaml", title: "Bibliographie")
