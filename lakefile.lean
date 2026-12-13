import Lake
open Lake DSL

package scFormal where

@[default_target]
lean_lib SC where
  srcDir := "Lean"

lean_exe scdiff where
  srcDir := "Lean"
  root := `Diff
