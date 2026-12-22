# Releasing Pyro

These steps release a new version, say 1.2.3. You need write access to this repository.

The workflows open pull requests, so **Allow GitHub Actions to create and approve pull requests** must be enabled under Settings > Actions > General. CI on those pull requests starts only after you click **Approve workflows to run**.

1. **Bump the version.** Open the [Prepare release](https://github.com/pyro-ppl/pyro/actions/workflows/release-prepare.yml) workflow, click **Run workflow** and enter `1.2.3`. It checks that Colab's PyTorch version is supported, updates the version strings and opens a pull request into `dev`.
2. **Merge the bump pull request** once CI passes. This starts the [Draft release](https://github.com/pyro-ppl/pyro/actions/workflows/release-draft.yml) workflow, which builds the package, tests it with the latest PyTorch and creates a draft release.
3. **Publish the release.** Check that CI passed on `dev`. Then open the draft on the [releases page](https://github.com/pyro-ppl/pyro/releases), edit the generated notes and click **Publish release**. GitHub creates the `1.2.3` tag, and [publish.yml](.github/workflows/publish.yml) uploads the package to [PyPI](https://pypi.org/project/pyro-ppl/). A version on PyPI cannot be replaced, so check everything before this step.
4. **Merge the pull request that syncs `master`.** `publish.yml` opens it after the upload. It makes the files on `master` identical to the release.
5. **Update the tutorials on the website:**
   ```sh
   cd $GITHUB/pyro-ppl/pyro
   git fetch origin --tags
   git checkout 1.2.3
   make install
   make tutorial
   cd $GITHUB/pyro-ppl/website
   cp -r ../pyro/tutorial/build/html/* examples/
   git add .
   git commit -m "Update tutorials"
   git push
   ```
6. **Announce the release**, linking to the release notes.

## If a workflow fails

- **Prepare release:** delete the `bump-to-1.2.3` branch if it was created, then run the workflow again. To do it by hand, run `python scripts/prepare_release.py 1.2.3` and open a pull request into `dev`.
- **Draft release:** rerun the failed jobs, or [create the release](https://github.com/pyro-ppl/pyro/releases/new) by hand with the tag `1.2.3`, targeting the commit that bumped the version.
- **Syncing `master`:** create the branch by hand, then open a pull request from it into `master`:
  ```sh
  git fetch origin master --tags
  git push origin "$(git commit-tree '1.2.3^{tree}' -p origin/master -m 'Sync master to release 1.2.3'):refs/heads/sync-master-1.2.3"
  ```
