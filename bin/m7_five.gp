# Run gnuplot here after bin/m7_five.jl. Both series are internally
# consistent in past and radial frequency, with different vintages of M7.
set terminal pngcairo size 1640,1120 font "Liberation Sans,18" enhanced
# Use -e 'pair=1' for a --pair reduction.
if (!exists("pair")) pair=0
nr=(pair ? 2 : 3)
set output "five.png"
set multiplot layout 2,2 rowsfirst margins .092,.965,.113,.812 spacing .121,.154
set border 3 lc rgb "#354257"
set tics nomirror out
set grid ytics lc rgb "#dde3eb" back
set style line 1 lc rgb "#136a98" pt 7 lw 2.8 ps 1.25
set style line 2 lc rgb "#d67428" pt 9 lw 2.8 ps 1.35
set style line 3 lc rgb "#07846b" pt 5 lw 2.8 ps 1.15
set style line 4 lc rgb "#136a98" pt 6 lw 1.9 ps 1.15 dt 2
set style line 5 lc rgb "#d67428" pt 8 lw 1.9 ps 1.25 dt 2
set style line 6 lc rgb "#07846b" pt 4 lw 1.9 ps 1.05 dt 2
set label 1 (pair ? "M7    /    Five radial periods at d/4 and d/6" : "M7    /    Five radial periods after hand-over") at screen .5,.956 center font ",27" tc rgb "#192d45"
set label 2 "Radial period" at screen .515,.036 center font ",17"
set arrow 1 from screen .255,.894 to screen .299,.894 nohead ls 1
set label 3 "Instantaneous, local quintic" at screen .31,.894 left
set arrow 2 from screen .578,.894 to screen .622,.894 nohead ls 4
set label 4 "Published M7" at screen .633,.894 left
set key opaque nobox samplen 1.9 spacing 1.2 font ",15"
set xtics 1
set xrange [.85:5.15]
set logscale y
set format y '10^{%L}'
set title "Peak phase difference (rad)"
set key bottom right horizontal
plot for [i=1:nr-1] "phase.tsv" u 2:(strcol(1) eq "published" ? column(i+3) : 1/0) w lp ls (i+3) notitle, \
     for [i=1:nr-1] "phase.tsv" u 2:(strcol(1) eq "local" ? column(i+3) : 1/0) w lp ls i title (i==1 ? "d/4 vs d/6" : "d/6 vs d/8")
unset logscale y
set format y '%g'
set title "Mean shrinkage rate / circular prediction − 1  (10^{-4})"
set key top center horizontal
set offsets 0,0,graph .23,graph .06
plot for [i=1:nr] "periods.tsv" u 3:(strcol(1) eq sprintf("published%d",2*i+2) ? 1e4*$8 : 1/0) w lp ls (i+3) notitle, \
     for [i=1:nr] "periods.tsv" u 3:(strcol(1) eq sprintf("local%d",2*i+2) ? 1e4*$8 : 1/0) w lp ls i title sprintf("d/%d",2*i+2)
set xrange [.88:4.12]
do for [i in "4 12"] {
    set title sprintf("Retarded flux / orbital energy loss − 1  (10^{-4}),  R = %s",i)
    c=(i eq "4" ? 11 : 14)
    plot for [j=1:nr] "periods.tsv" u 3:(strcol(1) eq sprintf("published%d",2*j+2) ? 1e4*column(c) : 1/0) w lp ls (j+3) notitle, \
         for [j=1:nr] "periods.tsv" u 3:(strcol(1) eq sprintf("local%d",2*j+2) ? 1e4*column(c) : 1/0) w lp ls j title sprintf("d/%d",2*j+2)
}
unset multiplot
