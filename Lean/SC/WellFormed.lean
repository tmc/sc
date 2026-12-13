import SC.Syntax

namespace SC

structure WellFormed (chart : Statechart) : Prop where
  orDefaults : AllOrStatesHaveDefault chart.root
  uniqueLabels : UniqueLabels chart.root

theorem all_or_states_have_one_default
    (chart : Statechart)
    (wellFormed : WellFormed chart) :
    AllOrStatesHaveDefault chart.root :=
  wellFormed.orDefaults

end SC
