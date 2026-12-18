// The project function defines how your document looks.
// It takes your content and some metadata and formats it.
// Go ahead and customize it to your liking!
#let date = datetime.today().display("[day].[month].[year]")
#let project(title: "", course-name: "", version : "", years: "", class: "", authors: (), body) = {
  // Set the document's basic properties.
  set document(author: authors, title: title)
  set page(numbering: "1", number-align: center, margin: (left:3cm, top:2cm,right:2cm,bottom:2cm))
  set text(font: "Libertinus Serif", lang: "en")
  set heading(numbering: "1.1")

  show raw.where(block: false): box.with(
    fill: luma(240),
    inset: (x: 3pt, y: 0pt),
    outset: (y: 3pt),
    radius: 2pt,
  )

  show outline.entry.where(
    level: 1
    ): it => {
      v(12pt, weak: true)
      strong(it)
  }

  show raw.where(block: true): block.with(
    breakable: false,
    fill: luma(240),
    inset: 10pt,
    radius: 4pt,
    width: 100%,
    clip: true,
  )

  image("mse-full.svg",width: 100%)

  // Title row.
  align(horizon)[
    #v(-2em)
    #block(text(weight: 500, 1.5em, course-name + " - " + class + " " + years))
    #v(1.5em)
    #block(text(weight: 700, 2.5em, title))
    #v(1em)
    #block(text(weight: 500, 1.25em, authors.join(", ", last: " and ")))
    #version - #date
  ]

  pagebreak(weak: true)

  outline()

  pagebreak(weak: true)
  // Main body.
  set par(justify: true)
  body
}
