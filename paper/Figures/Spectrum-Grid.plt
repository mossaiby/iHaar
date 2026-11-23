# Spectrum figure (a): cell sizes of the random graded grid (48 cells, sizes spread over three decades).
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Spectrum-Grid.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Spectrum-Grid." . fmt
load "common.gp"

#set grid
#set logscale x
set logscale y
#set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xlabel "{/:Italic x}"
set ylabel "cell size {/:Italic h_k}"
set xr [0:1]
set yr [1e-4:1]
set xtics 0.2
unset key

plot "data/spec_grid.csv" using 1:2 w p ls 1
