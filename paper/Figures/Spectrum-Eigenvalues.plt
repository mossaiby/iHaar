# Spectrum figure (b): eigenvalues of D2 on the grid of Spectrum-Grid.plt, both end conditions.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Spectrum-Eigenvalues.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Spectrum-Eigenvalues." . fmt
load "common.gp"

#set grid
#set logscale x
set logscale y
#set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xlabel "index {/:Italic k}"
set ylabel "−{/:Italic λ_k}"
set xr [0:50]
set yr [1:1e10]
set xtics 10
set key top left

plot "data/spec_eigs.csv" using 1:2 title "values prescribed" w p ls 1, \
     ""                   using 3:4 title "zero slopes"       w p ls 2 pt 4
