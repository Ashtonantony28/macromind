# designs/nanoxl POST_PDN_TCL: check that pdngen put no li1-met3 power shape on top of a macro (those
# layers belong to the SRAM; the macro grids in pdn.tcl should keep the core grid off them).
set block [ord::get_db_block]
set mboxes {}
foreach inst [$block getInsts] {
  if {[[$inst getMaster] isBlock]} {
    set b [$inst getBBox]
    lappend mboxes [list [$b xMin] [$b yMin] [$b xMax] [$b yMax]]
  }
}
set bad 0
foreach net [$block getNets] {
  if {![$net isSpecial]} { continue }
  foreach sw [$net getSWires] {
    foreach w [$sw getWires] {
      if {[$w isVia]} { continue }
      if {[lsearch -exact {li1 met1 met2 met3} [[$w getTechLayer] getName]] < 0} { continue }
      set x1 [$w xMin]; set y1 [$w yMin]; set x2 [$w xMax]; set y2 [$w yMax]
      foreach mb $mboxes {
        lassign $mb a b c d
        if {$x2 > $a && $x1 < $c && $y2 > $b && $y1 < $d} { incr bad }
      }
    }
  }
}
puts "nanoxl pdn: $bad li1-met3 power shapes overlap one of [llength $mboxes] macros"
if {$bad > 0} { error "nanoxl pdn: power shapes on macros" }
