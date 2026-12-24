# Security

**Report a vulnerability** with GitHub's private reporting: the repository's **Security** tab, then **Report a
vulnerability**. Please do not open a public issue. Include the version, the steps and the effect. This is a personal
project, so there is no guaranteed response time.

**In scope:** a submitted file that causes code to run, a network request, a file read outside the scanned folder, a
crash that stops a scan, a clickable link or script in the demo, or a damaged or partly read file that is not marked
"Needs review".

**Not a vulnerability:** a malicious skill that gets a low score, or a harmless one that is flagged. Both are expected
and measured in the README. A new evasion trick is welcome as a normal issue, described without a working payload.

**What the tool does to stay safe**

- It treats files as text. It never runs, imports or downloads anything from them.
- It caps the bytes read, and tests its patterns against hostile input for speed.
- The scan does not follow links to folders, or links to files found inside a folder. A link to a file that you name
  yourself is read.
- The GitHub Action stops Python from importing modules out of the repository being scanned.
- The demo listens on your own machine only. The API has no login or rate limit, so do not expose it to the internet.
- Load only a model you trained yourself. Model files can run code when opened.
