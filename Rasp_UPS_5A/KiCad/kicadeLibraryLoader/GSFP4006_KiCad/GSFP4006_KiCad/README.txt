GSFP4006 — KiCad symbol and footprint
====================================

Files
  GSFP4006.kicad_sym: symbol library, symbol GSFP4006
  GSFP4006.pretty/GSFP4006_PPAK5x6.kicad_mod: footprint library

Install in KiCad 9 or 10
  1. Extract this folder somewhere permanent, preferably in your project.
  2. Schematic Editor > Preferences > Manage Symbol Libraries > Project
     Specific Libraries > Add existing library. Select GSFP4006.kicad_sym.
     Keep the library nickname GSFP4006.
  3. PCB Editor > Preferences > Manage Footprint Libraries > Project
     Specific Libraries > Add existing library. Select the GSFP4006.pretty
     FOLDER. Keep the library nickname GSFP4006.
  4. Place GSFP4006:GSFP4006. Its footprint is already assigned to
     GSFP4006:GSFP4006_PPAK5x6.

Pin mapping, TOP VIEW of the footprint
  Left side from top to bottom: 1=S, 2=S, 3=S, 4=G.
  Right side: four drain fingers, all joined to the exposed drain plate.
  KiCad pad 5 = that entire drain connection (physical terminals 5 through 8
  and exposed metal together). There is no separate pad 6, 7, 8, or 9.
  The source pins are stacked in the symbol; wiring S connects pins 1–3.
  The pin-1 triangle is beside the top source pad, not the gate.

Footprint basis and existing PCB
  The solder lands, mask, paste, origin and numbering are copied unchanged
  from KiCad 9 Package_TO_SOT_SMD:TDSON-8-1. This preserves the land pattern
  used in your existing design. The four drain fingers appear in the solder
  mask and paste; the underlying drain copper is one continuous pad 5.
  Only the footprint identity, metadata, fabrication body outline and
  silkscreen body lines were adapted. No machine-specific 3D-model path is
  included.

  Copper geometry, millimeters:
    Pads 1–4: center x=-2.900, y=-1.905/-0.635/+0.635/+1.905;
              size 0.850 x 0.500; 1.270 pitch.
    Pad 5: center (+1.050, 0), size 4.550 x 4.410.
    Fabrication body: 5.900 across leads x 5.200 along each row (maxima).

  This is an adaptation of an existing KiCad land pattern, not a land
  pattern specified or certified by Good-Ark. The supplied datasheet gives
  package dimensions but no recommended PCB or stencil drawing. The small
  land width is 0.500 mm, while terminal width b can reach 0.550 mm; it
  intentionally retains the original PCB's land geometry. For a new PCB
  release, consider wider lands with your assembler rather than assuming
  this existing pattern is a newly optimized GSFP4006 land pattern.

  Do not replace the footprint on an already manufactured board merely to
  change the part number. You can instead keep the original footprint,
  use this symbol, and override its Footprint field to
  Package_TO_SOT_SMD:TDSON-8-1. If updating an existing schematic, preserve
  the Q reference and check the S/G/D net mapping before updating the PCB.

Datasheet checked
  User-provided GSFP4006.pdf, Doc.USGSFP4006xSR2.1, Nov. 2024:
  page 1 terminal-function illustration; page 4 package outline.
  https://goodarksemi.com/docs/datasheets/mosfets/GSFP4006.pdf
  Terminal numbering follows KiCad's combined-drain TDSON-8-1 convention;
  the Good-Ark datasheet illustrates S/G/D but does not print pin numbers.

Electrical scope
  These files define connectivity and physical lands. They do not by
  themselves qualify the GSFP4006 as a replacement in every circuit.
  Its total gate charge is 55 nC typical at Vgs=10 V; confirm the ideal-diode
  controller's gate-charge / startup requirements when substituting it.

Validation
  See VALIDATION.txt for KiCad parser, pin-map and copper-comparison checks.

Attribution
  Adapted from KiCad 9 library files by the KiCad Community:
    Transistor_FET:CSD17578Q5A (symbol graphics and stacked-pin layout)
    Package_TO_SOT_SMD:TDSON-8-1 (copper, mask, paste and courtyard)
  Original and adapted library data: CC BY-SA 4.0 with the KiCad exception
  for electronic designs. See LICENSE-KiCad.txt.
  https://gitlab.com/kicad/libraries/kicad-symbols
  https://gitlab.com/kicad/libraries/kicad-footprints

Optional .example library-table files show project-relative entries; merge
entries if needed. Do not overwrite your existing library tables with them.
