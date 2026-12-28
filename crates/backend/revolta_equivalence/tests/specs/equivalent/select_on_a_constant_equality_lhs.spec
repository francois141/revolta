// A select on `x == y` or `x != y` whose sides differ by a constant. (left side)
dim N;
array a[N];
array out[N];

out[i] = where(where(a[i] - a[i] != 0, 1, 0) != 0, 0, a[i]) + where(a[i] + 1 == a[i], a[i], 0);
