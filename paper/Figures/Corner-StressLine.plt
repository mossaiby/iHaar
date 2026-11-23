# Corner example: von Mises stress along the line at 45 degrees into the body, adapted grid versus exact field.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Corner-StressLine.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Corner-StressLine." . fmt
load "common.gp"

#set grid
set logscale x
set logscale y
set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xlabel "distance to the singular point"
set ylabel "von Mises stress"
set xr [1e-5:1]
set yr [1:1e3]
set key top right

# smallest cell of the adapted grid (printed by export_plot_data.py)
hmin = 6.103515625e-05
set arrow 1 from hmin, graph 0 to hmin, graph 1 nohead lc "gray50" dt (2,2) lw 1
set label 1 "smallest cell" at hmin * 1.4, 1.6 font ",7"

plot "data/el_vm_line.csv" using 1:2 title "exact"        w l ls 3, \
     ""                    using 3:4 title "HWCM"  w p ls 1 pt 6 ps 0.6
