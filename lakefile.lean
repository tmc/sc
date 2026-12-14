import Lake
open Lake DSL

package SC where

@[default_target]
lean_lib SC where
  srcDir := "Lean"

lean_exe explore where
  srcDir := "Lean"
  root := `FindJoin

lean_exe scdiff where
  srcDir := "Lean"
  root := `Diff

@[test_driver]
lean_lib SCTests where
  srcDir := "Lean"
  roots := #[`SCTests, `TrafficLight, `Batch, `FindJoin]
