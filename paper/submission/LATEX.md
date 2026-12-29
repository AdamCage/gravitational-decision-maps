# Article source for SIMODS

The main file is article.tex. It includes the bibliography, the TikZ drawing and the generated table through local TeX inputs. All TeX files must stay together. The cover letter and numerical materials are separate.

To build the review PDF in this directory with Python and Tectonic, run

~~~text
python -B build_article.py --output article.pdf --log article.log
~~~

The helper uses an isolated working directory, fetches the unmodified online-only SIAM class from SIAM, verifies its digest and checks the final log. A first run may download TeX packages. With an existing official class file, use

~~~text
python -B build_article.py --class-file PATH_TO_siamonline250211.cls --output article.pdf --log article.log
~~~

The class is available from the [SIAM journal author page](https://epubs.siam.org/journal-authors). The package does not redistribute the class. Running Tectonic on the main file alone without that class activates a portable layout with a different page count.

SHA256SUMS.json records the bytes of this source snapshot. It excludes generated output and itself. The presence of a compilable snapshot conveys no authorship, approval, responsibility statement or submission status. For initial submission, consult the [journal instructions](https://epubs.siam.org/simods/instructions-for-authors) and the [AI policy](https://epubs.siam.org/artificial-intelligence).
