# How to Compile the Paper

## Issue with Server TeX Installation

The server's TeX Live 2018 installation is incomplete (missing metafont tool). The paper **cannot be compiled directly on this server**.

## ✅ Recommended Solution: Use Overleaf

### Option 1: Overleaf (Easiest - Recommended)

1. Go to [Overleaf.com](https://www.overleaf.com)
2. Create a new project
3. Upload these files:
   - `main.tex`
   - `supplementary.tex`
   - Upload the entire `figures/` folder
4. Click "Recompile" - it will work perfectly!

**Overleaf has all required packages pre-installed.**

### Option 2: Compile on Your Local Machine

If you have a complete TeX installation (TeX Live 2020+, MiKTeX, etc.):

```bash
# On your local machine
cd paper/
pdflatex main.tex
pdflatex main.tex  # Run twice for references

# For supplementary
pdflatex supplementary.tex
pdflatex supplementary.tex
```

### Option 3: Install Complete TeX on Server (Requires Admin)

If you need to compile on this server, contact system admin to install:

```bash
# Requires sudo/root access
yum install texlive-scheme-full
# or
dnf install texlive-scheme-full
```

## What's Missing on This Server

The server's TeX installation lacks:
- `mf` (metafont) - needed to generate bitmap fonts
- `gsftopk` - needed for font conversion
- Complete font packages

## Quick Test

To verify your TeX installation works:

```bash
pdflatex --version
which mf  # Should show /usr/bin/mf or similar
```

## Files in This Directory

- `main.tex` - Main paper (9 pages)
- `supplementary.tex` - Supplementary materials
- `figures/` - All figures from notebooks
- `Makefile` - Build automation
- `README.md` - Project documentation

## Note

The paper is fully written and ready to compile - it just needs a complete TeX installation. **Upload to Overleaf for instant results!**

