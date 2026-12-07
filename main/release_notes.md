# Release Notes

## v2.1.0: Shimmy 2.1.0

*Released on 2026-12-01 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v2.1.0) - [PyPI](https://pypi.org/project/shimmy/v2.1.0/)*

<h2>Shimmy 2.1.0 Release Notes:</h2>
<p>This release adds support for DeepMind AndroidEnv, fixes compatibility issues with Gym and dm-control, and updates the documentation. Python 3.11 or newer is now required, and support for BSuite, DmLab and Melting Pot has been removed.</p>
<h3>Breaking Changes</h3>
<ul>
<li>Drop Python 3.10 support (<a href="https://github.com/Farama-Foundation/Shimmy/pull/164" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/164/hovercard">#164</a>).</li>
<li>Remove BSuite, DmLab and Melting Pot wrappers because these projects are unmaintained and upstream issues prevent reliable support (<a href="https://github.com/Farama-Foundation/Shimmy/pull/142" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/142/hovercard">#142</a>).</li>
</ul>
<h3>New Features and Improvements</h3>
<ul>
<li>Add <code>AndroidEnvCompatibilityV0</code> for DeepMind AndroidEnv. Install with <code>pip install "shimmy[android-env]"</code> (<a href="https://github.com/Farama-Foundation/Shimmy/pull/143" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/143/hovercard">#143</a>).</li>
</ul>
<h3>Bug Fixes</h3>
<ul>
<li>Fix Gym v21 seeding, preserve <code>Discrete</code> space start offsets, and handle <code>Graph</code> spaces without edges (<a href="https://github.com/Farama-Foundation/Shimmy/pull/152" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/152/hovercard">#152</a>, <a href="https://github.com/Farama-Foundation/Shimmy/pull/150" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/150/hovercard">#150</a>, <a href="https://github.com/Farama-Foundation/Shimmy/pull/158" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/158/hovercard">#158</a>).</li>
<li>Preserve dm_env discrete specification dtypes on Gymnasium 1.3.0 or newer and correctly handle scalar rewards stored in arrays or sequences (<a href="https://github.com/Farama-Foundation/Shimmy/pull/157" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/157/hovercard">#157</a>, <a href="https://github.com/Farama-Foundation/Shimmy/pull/162" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/162/hovercard">#162</a>).</li>
<li>Match dm-control multi-agent actions by agent name, and correctly report soccer time limits as truncations and goals as terminations (<a href="https://github.com/Farama-Foundation/Shimmy/pull/166" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/166/hovercard">#166</a>, <a href="https://github.com/Farama-Foundation/Shimmy/pull/168" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/168/hovercard">#168</a>).</li>
</ul>
<h2>New Contributors</h2>
<ul>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4735586016" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/148" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/148/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/148">#148</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/BolunDai0216/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/BolunDai0216">@BolunDai0216</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4762871004" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/149" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/149/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/149">#149</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/teddytennant/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/teddytennant">@teddytennant</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4839664083" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/150" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/150/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/150">#150</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/jkterry1/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/jkterry1">@jkterry1</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5043803216" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/155" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/155/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/155">#155</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/DenisDrobyshev/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/DenisDrobyshev">@DenisDrobyshev</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5172587035" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/157" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/157/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/157">#157</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/jyotirmaypaliwal/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/jyotirmaypaliwal">@jyotirmaypaliwal</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5773516785" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/164" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/164/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/164">#164</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/mottopanikeiku/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/mottopanikeiku">@mottopanikeiku</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5840536724" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/166" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/166/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/166">#166</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/salma2vec/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/salma2vec">@salma2vec</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="6005805660" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/168" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/168/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/168">#168</a></li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Shimmy/compare/v2.0.1...v2.1.0"><tt>v2.0.1...v2.1.0</tt></a></p>

## v2.0.1: Shimmy 2.0.1

*Released on 2026-04-10 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v2.0.1) - [PyPI](https://pypi.org/project/shimmy/v2.0.1/)*

<p>The last Shimmy release was nearly 18 months ago, this release primarily add explicit support python 3.10 to 3.14 versions.</p>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Shimmy/compare/v2.0.0...v2.0.1"><tt>v2.0.0...v2.0.1</tt></a></p>

## v2.0.0: Shimmy 2.0.0

*Released on 2024-05-21 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v2.0.0) - [PyPI](https://pypi.org/project/shimmy/v2.0.0/)*

<p>This release updates Shimmy to support Gymnasium <code>&gt;= 1.0.0a1</code>. Most importantly, this affects how environments are registered using Shimmy and Atari is now removed (don’t worry, <a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment">ale-py</a> now natively supports Gymnasium so there is just no need for Shimmy to do this anymore).</p>
<p>In Gymnasium <code>&lt; 1.0</code>, python modules could configure themselves to be loaded on <code>import gymnasium</code> removing the need for <code>import shimmy</code>, however, behind the scenes, this caused significant issues. Therefore, the development team took the decision to remove this feature from Gymnasium <code>v1.0</code>. Moving forward, using Shimmy, users must <code>import shimmy</code> for environments to be registered to then be created. For example,</p>
<div class="highlight highlight-source-python notranslate position-relative overflow-auto" data-snippet-clipboard-copy-content="import gymnasium as gym
import shimmy  # this is now necessary

gym.register_envs(shimmy)  # unnecessary but prevents IDEs from complaining

env = gym.make(&quot;dm_control/swingup-v0&quot;, render_mode=&quot;human&quot;)

obs, info = env.reset()
episode_over = False
while not episode_over:
	action = policy(obs)  # replace with actual policy
	obs, reward, terminated, truncated, info = env.step(action)
	episode_over = terminated or truncated
env.close()"><pre><span class="pl-k">import</span> <span class="pl-s1">gymnasium</span> <span class="pl-k">as</span> <span class="pl-s1">gym</span>
<span class="pl-k">import</span> <span class="pl-s1">shimmy</span>  <span class="pl-c"># this is now necessary</span>

<span class="pl-s1">gym</span>.<span class="pl-c1">register_envs</span>(<span class="pl-s1">shimmy</span>)  <span class="pl-c"># unnecessary but prevents IDEs from complaining</span>

<span class="pl-s1">env</span> <span class="pl-c1">=</span> <span class="pl-s1">gym</span>.<span class="pl-c1">make</span>(<span class="pl-s">"dm_control/swingup-v0"</span>, <span class="pl-s1">render_mode</span><span class="pl-c1">=</span><span class="pl-s">"human"</span>)

<span class="pl-s1">obs</span>, <span class="pl-s1">info</span> <span class="pl-c1">=</span> <span class="pl-s1">env</span>.<span class="pl-c1">reset</span>()
<span class="pl-s1">episode_over</span> <span class="pl-c1">=</span> <span class="pl-c1">False</span>
<span class="pl-k">while</span> <span class="pl-c1">not</span> <span class="pl-s1">episode_over</span>:
	<span class="pl-s1">action</span> <span class="pl-c1">=</span> <span class="pl-en">policy</span>(<span class="pl-s1">obs</span>)  <span class="pl-c"># replace with actual policy</span>
	<span class="pl-s1">obs</span>, <span class="pl-s1">reward</span>, <span class="pl-s1">terminated</span>, <span class="pl-s1">truncated</span>, <span class="pl-s1">info</span> <span class="pl-c1">=</span> <span class="pl-s1">env</span>.<span class="pl-c1">step</span>(<span class="pl-s1">action</span>)
	<span class="pl-s1">episode_over</span> <span class="pl-c1">=</span> <span class="pl-s1">terminated</span> <span class="pl-c1">or</span> <span class="pl-s1">truncated</span>
<span class="pl-s1">env</span>.<span class="pl-c1">close</span>()</pre></div>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Shimmy/compare/v1.3.0...v2.0.0"><tt>v1.3.0...v2.0.0</tt></a></p>

## v1.3.0: Shimmy 1.3.0

*Released on 2023-10-17 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.3.0) - [PyPI](https://pypi.org/project/shimmy/v1.3.0/)*

<h2>Shimmy 1.3.0 Release Notes:</h2>
<p>This release updates Shimmy's Melting Pot wrapper to use Melting Pot's <a href="https://pypi.org/project/dm-meltingpot/" rel="nofollow">pypi release</a>, and includes a minor rendering bugfix for dm_control,</p>
<ul>
<li>Note: Melting Pot requires python version &gt;= 3.10, please upgrade your python installation if you intend to use this wrapper</li>
</ul>
<h3>Breaking Changes</h3>
<ul>
<li><code>install_melting_pot.sh</code> has been removed, as it is no longer necessary for installation because we are using Melting Pot's pypi release
<ul>
<li>To install all required dependencies, simply run <code>pip install shimmy[meltingpot]</code></li>
</ul>
</li>
</ul>
<h3>New Features and Improvements</h3>
<ul>
<li>Update Melting Pot wrapper to use pypi release (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1911795143" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/111" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/111/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/111">#111</a>)</li>
</ul>
<h3>Bug Fixes</h3>
<ul>
<li>Fix dm_control rendering bug when human mode is used by (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1822634030" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/104" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/104/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/104">#104</a>)</li>
</ul>
<h3>Contributors</h3>
<p><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/elliottower/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/elliottower">@elliottower</a>, <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a>, <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/spiglerg/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/spiglerg">@spiglerg</a> <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/KaleabTessera/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/KaleabTessera">@KaleabTessera</a></p>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Shimmy/compare/v1.2.1...v1.3.0"><tt>v1.2.1...v1.3.0</tt></a></p>

## v1.2.1: Shimmy 1.2.1

*Released on 2023-07-21 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.2.1) - [PyPI](https://pypi.org/project/shimmy/v1.2.1/)*

<h2>Shimmy 1.2.1 Release Notes:</h2>
<p>This is a minor hotfix which solves an issue where the Melting Pot dockerfile was not running successfully, leading to CI failures and making our install scripts fail.</p>
<p>Note: DeepMind is working towards fully pip-installable modules for <code>dmlab2d</code> (<a href="https://github.com/deepmind/lab2d/deployments/activity_log?environment=pypi">link</a>)and <code>meltingpot</code> (<a href="https://github.com/deepmind/meltingpot/deployments/activity_log?environment=pypi">link</a>), but both are currently in pre-release alpha stage, and currently are not fully functional for our usage.</p>
<h3>Bug Fixes</h3>
<ul>
<li>Fix meltingpot dockerfile (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1815062775" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/102" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/102/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/102">#102</a>)</li>
<li>Fix meltingpot install script (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1815179875" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/103" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/103/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/103">#103</a>)</li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Shimmy/compare/v1.2.0...v1.2.1"><tt>v1.2.0...v1.2.1</tt></a></p>

## v1.2.0: Shimmy 1.2.0

*Released on 2023-07-21 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.2.0) - [PyPI](https://pypi.org/project/shimmy/v1.2.0/)*

<h2>Shimmy 1.2.0 Release Notes:</h2>
<p>This release drops Python 3.7 support in favor of Python 3.11, updates the OpenSpiel wrapper to be fully consistent with PettingZoo including seeding and observation/action spaces, and includes some minor documentation updates. This release also fixes minor compatibility issues with Gymnasium 0.29.0 and PettingZoo 1.24.0, which is being released alongside this release.</p>
<h3>Breaking Changes</h3>
<ul>
<li>Python 3.7 has reached its end of life support (<a href="https://endoflife.date/python" rel="nofollow">link</a>), therefore, we have dropped support for it in favor of 3.11.</li>
<li>Observation spaces and action spaces in OpenSpiel wrapper are now indexed by agent name, rather than agent ID, to match PettingZoo
<ul>
<li>This brings the wrapper to fully match PettingZoo's environment format, enabling easier usage with wrappers and external training libraries</li>
</ul>
</li>
</ul>
<h3>New Features and Improvements</h3>
<ul>
<li>Python 3.11 support has been added (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1806711386" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/100" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/100/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/100">#100</a>)</li>
<li>Update pre-commit config to match Gymnasium (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1806702851" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/99" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/99/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/99">#99</a>)
<ul>
<li>CI now ensures proper formatting for toml and yml files, checks that shell scripts have shebangs and can be executed, etc.</li>
</ul>
</li>
</ul>
<h3>Bug Fixes</h3>
<ul>
<li>OpenSpiel wrapper: fix obs/action space, seeding, and reset config (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1806275433" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/96" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/96/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/96">#96</a>)</li>
<li>OpenSpiel wrapper: fix calling reset() with no seed, make obs/act spaces fully match PettingZoo (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1806697615" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/97" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/97/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/97">#97</a>)</li>
</ul>
<h3>Documentation Updates</h3>
<ul>
<li>Add badges: pre-commit, black, DOI badge from Zenodo (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1801752621" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/95" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/95/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/95">#95</a>)</li>
<li>Fix documentation for installing multiple extras to be correct syntax (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1760776193" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/93" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/93/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/93">#93</a>)</li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Shimmy/compare/v1.1.0...v1.2.0"><tt>v1.1.0...v1.2.0</tt></a></p>

## v1.1.0: Shimmy 1.1.0

*Released on 2023-06-15 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.1.0) - [PyPI](https://pypi.org/project/shimmy/v1.1.0/)*

<h2><strong>Shimmy 1.1.0 Release Notes:</strong></h2>
<p>This is a small bug fix release which fixes rendering issues in the dm-control compatibility wrapper.</p>
<h3>Breaking changes</h3>
<ul>
<li>The dm-control compatibility environment used the <code>env.control_timesteps()</code> for the render frames per second (<code>render_fps</code>), however, this value is the interval between actions per seconds, i.e., <code>0.04</code>. This was fixed to be the actual <code>fps</code>, by multiplying by 1000. (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1758513506" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/91" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/91/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/91">#91</a>)</li>
<li>A <code>dt</code> attribute was added to the dm-control compatibility environment that is equivalent to the mujoco environment <code>dt</code> attribute. (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1758513506" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/91" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/91/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/91">#91</a>)</li>
<li>Modified the rendering in dm-control compatibility, removing <code>render_height</code>, <code>render_width</code>, <code>camera_id</code> and <code>scene_callback</code> in favor of <code>render_kwargs</code>.  (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1759134580" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/92" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/92/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/92">#92</a>)
<ul>
<li>As such users should specify kwargs in the dm-control engine render function, i.e., <code>height</code>, <code>width</code>, <code>camera_id</code> and <code>scene_callback</code>.</li>
<li>Additionally, this will use the default dm-control arguments unless overridden by the user <code>render_kwargs</code>.</li>
</ul>
</li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Shimmy/compare/v1.0.1...v1.1.0"><tt>v1.0.1...v1.1.0</tt></a></p>

## v1.0.1: Shimmy 1.0.1

*Released on 2023-05-24 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.0.1) - [PyPI](https://pypi.org/project/shimmy/v1.0.1/)*

<h2><strong>Shimmy 1.0.1 Release Notes:</strong></h2>
<p>This release is a small hotfix which updates the multi-agent environments to PettingZoo 1.23.0, and fixes seeding issues with OpenSpiel and DM control multi-agent. It also fixes setup.py to properly install gym v21, and updates testing accordingly. Documentation updates include minor quality of life changes.</p>
<h3><strong>Bug Fixes</strong></h3>
<ul>
<li>Update DM control multi agent and melting pot to PettingZoo 1.23.0 API, fix seeding (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1722788455" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/87" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/87/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/87">#87</a>)</li>
<li>Update OpenSpiel to PettingZoo 1.23.0 API, fix API test &amp; seeding (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1707953621" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/80" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/80/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/80">#80</a>)</li>
<li>Fix setup.py for gym v21 (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1724411032" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/88" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/88/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/88">#88</a>)</li>
</ul>
<h3><strong>Documentation Updates</strong></h3>
<ul>
<li>Allow users to view source code of referenced objects on the website (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1706960882" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/78" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/78/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/78">#78</a>)</li>
<li>Add text logo to homepage, matching other Farama sites (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1707576563" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/79" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/79/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/79">#79</a>)</li>
<li>Fix homepage mobile images being squished (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1708033305" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/81" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/81/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/81">#81</a>)</li>
<li>Fix typo on homepage image grid (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1718316204" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/86" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/86/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/86">#86</a>)</li>
<li>Create CITATION.cff to allow easier citation of the repository (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1716659949" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/83" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/83/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/83">#83</a>)</li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Shimmy/compare/v1.0.0...v1.0.1"><tt>v1.0.0...v1.0.1</tt></a></p>

## v1.0.0: Shimmy 1.0.0: Shimmy Becomes Mature

*Released on 2023-04-25 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v1.0.0) - [PyPI](https://pypi.org/project/shimmy/v1.0.0/)*

<h2><strong>Shimmy 1.0.0 Release Notes:</strong></h2>
<p>We are excited to announce the mature release of <a href="https://shimmy.farama.org/" rel="nofollow">Shimmy</a>, an API compatibility tool for converting external RL environments to the <a href="https://gymnasium.farama.org/" rel="nofollow">Gymnasium</a> and <a href="https://pettingzoo.farama.org/" rel="nofollow">PettingZoo</a> APIs. This allows users to access a wide range of single and multi-agent environments, all under a single standard API.</p>
<p>Within Reinforcement learning (RL), a number of API's are used to implement environments, with limited ability to convert between them. This makes training agents across different APIs highly difficult. Shimmy addresses this issue by integrating a range of APIs into the Farama ecosystem. This is part of the <a href="https://farama.org/" rel="nofollow">Farama Foundation</a>'s greater goal of creating a unified and user-friendly ecosystem for open-source reinforcement learning software, for both research and industry.</p>
<p>We plan to maintain Shimmy for the long term, and are welcome to new contributions or suggestions. Future plans include general <a href="https://github.com/deepmind/dm_env">DM Env</a> and <a href="https://github.com/deepmind/lab2d">DM lab2d</a> support, and additional environments such as <a href="https://github.com/deepmind/ai-safety-gridworlds">ai-safety-gridworlds</a>.</p>
<p>Shimmy's documentation can be found at <a href="https://shimmy.farama.org/" rel="nofollow">shimmy.farama.org</a>. This includes an overview of each environment with screenshots, installation instructions, full usage scripts, and API information.</p>
<h2>Environments</h2>
<h3>Single-agent (Gymnasium wrappers):</h3>
<ul>
<li><a href="https://github.com/mgbellemare/Arcade-Learning-Environment">Arcade Learning Environments</a></li>
<li><a href="https://shimmy.farama.org/contents/bsuite/" rel="nofollow">DeepMind Behavior Suite</a></li>
<li><a href="https://github.com/deepmind/dm_control/">DeepMind Control</a></li>
<li><a href="https://github.com/deepmind/lab">DeepMind Lab</a></li>
<li><a href="https://github.com/openai/gym">OpenAI Gym</a> - <a href="https://github.com/openai/gym/releases/tag/v0.21.0">V21</a></li>
<li><a href="https://github.com/openai/gym">OpenAI Gym</a> - <a href="https://github.com/openai/gym/releases/tag/0.26.0">V26</a> (breaking API change)</li>
</ul>
<h3>Multi-agent (PettingZoo wrappers):</h3>
<ul>
<li><a href="https://github.com/deepmind/open_spiel">DeepMind OpenSpiel</a></li>
<li><a href="https://github.com/deepmind/dm_control/blob/main/dm_control/locomotion/soccer/README.md">DeepMind Control: Soccer</a></li>
<li><a href="https://github.com/deepmind/meltingpot">DeepMind Melting Pot</a></li>
</ul>
<p>Single-agent environments can be easily loaded using Gymnasium’s <a href="https://gymnasium.farama.org/api/registry/" rel="nofollow">registry </a>and <code>make()</code> function as follows:</p>
<div class="highlight highlight-source-python notranslate position-relative overflow-auto" data-snippet-clipboard-copy-content="import gymnasium as gym
env = gym.make(&quot;dm_control/acrobot-swingup_sparse-v0&quot;, render_mode=&quot;human&quot;)"><pre><span class="pl-k">import</span> <span class="pl-s1">gymnasium</span> <span class="pl-k">as</span> <span class="pl-s1">gym</span>
<span class="pl-s1">env</span> <span class="pl-c1">=</span> <span class="pl-s1">gym</span>.<span class="pl-c1">make</span>(<span class="pl-s">"dm_control/acrobot-swingup_sparse-v0"</span>, <span class="pl-s1">render_mode</span><span class="pl-c1">=</span><span class="pl-s">"human"</span>)</pre></div>
<p>Multi-agent environments can be loaded with PettingZoo as follows:</p>
<div class="highlight highlight-source-python notranslate position-relative overflow-auto" data-snippet-clipboard-copy-content="from shimmy import MeltingPotCompatibilityV0
env = MeltingPotCompatibilityV0(substrate_name=&quot;prisoners_dilemma_in_the_matrix_\_arena&quot;, render_mode=&quot;human&quot;)"><pre><span class="pl-k">from</span> <span class="pl-s1">shimmy</span> <span class="pl-k">import</span> <span class="pl-v">MeltingPotCompatibilityV0</span>
<span class="pl-s1">env</span> <span class="pl-c1">=</span> <span class="pl-en">MeltingPotCompatibilityV0</span>(<span class="pl-s1">substrate_name</span><span class="pl-c1">=</span><span class="pl-s">"prisoners_dilemma_in_the_matrix_\_arena"</span>, <span class="pl-s1">render_mode</span><span class="pl-c1">=</span><span class="pl-s">"human"</span>)</pre></div>
<h2>Breaking Changes</h2>
<p><code>OpenspielCompatibilityV0</code> has been renamed to <code>OpenSpielCompatibilityV0</code> (correct spelling of <a href="https://github.com/deepmind/open_spiel">OpenSpiel</a>)</p>
<p>Since the v0.21.0 release, the <code>setup.py</code> has been updated to include separate install options for gym V21 and V26:</p>
<ul>
<li>Instead of <code>pip install shimmy[gym]</code>, you must select either: <code>pip install shimmy[gym-v21]</code> or <code>pip install shimmy[gym-v26]</code></li>
</ul>
<h2>New Features and Improvements</h2>
<p>This release adds support for three additional environments:</p>
<ul>
<li><a href="https://github.com/deepmind/lab">DeepMind Lab</a> (single-agent)</li>
<li><a href="https://shimmy.farama.org/contents/bsuite/" rel="nofollow">DeepMind Behavior Suite</a> (single-agent)</li>
<li><a href="https://github.com/deepmind/meltingpot">DeepMind Melting Pot</a> (multi-agent)</li>
</ul>
<p>This release also expands automated testing to cover each environment (<a href="https://github.com/Farama-Foundation/Shimmy/pull/51" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/51/hovercard">#51</a>) and adds pickling tests (<a href="https://github.com/Farama-Foundation/Shimmy/pull/53" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/53/hovercard">#53</a>), ensuring that each environment can be serialized/deserialized via <a href="https://docs.python.org/3/library/pickle.html" rel="nofollow">pickle</a>.</p>
<p><a href="https://docs.docker.com/engine/reference/builder/" rel="nofollow">Dockerfiles</a> have been expanded to cover each environment (<a href="https://github.com/Farama-Foundation/Shimmy/pull/52" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/52/hovercard">#52</a>), located in <a href="https://github.com/Farama-Foundation/Shimmy/tree/main/bin">/bin/</a>. These are primarily used for automated testing, but can also be used locally (<a href="https://github.com/Farama-Foundation/Shimmy/pull/65" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/65/hovercard">#65</a>), allowing environments to be used on any platform (see <a href="https://shimmy.farama.org/content/getting_started/#docker" rel="nofollow">Getting Started: Docker</a> for more information).</p>
<p>The <a href="https://github.com/deepmind/lab">DeepMind Lab</a> and <a href="https://github.com/deepmind/meltingpot">Melting Pot</a> environments are not available in distributed releases (via <a href="https://pypi.org/" rel="nofollow">PyPi</a> or elsewhere), and thus cannot be easily installed via <code>pip install</code>. For these environments, we provide full <a href="https://github.com/Farama-Foundation/Shimmy/tree/main/scripts">installation scripts</a> for both MacOS and Linux.</p>
<ul>
<li><a href="https://github.com/Farama-Foundation/Shimmy/blob/main/scripts/install_dm_lab.sh">/scripts/install_dm_lab.sh</a></li>
<li><a href="https://github.com/Farama-Foundation/Shimmy/blob/main/scripts/install_melting_pot.sh">/scripts/install_melting_pot.sh</a></li>
</ul>
<h2>Bug Fixes and Documentation Updates</h2>
<p>This release includes a major documentation overhaul, updating the project to comply with Farama <a href="https://farama.org/project_standards" rel="nofollow">Project Standards</a> (<a href="https://github.com/Farama-Foundation/Shimmy/pull/66" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/66/hovercard">#66</a>). This includes a <a href="https://shimmy.farama.org/content/getting_started/" rel="nofollow">Getting Started</a> page, with installation information, and a <a href="https://shimmy.farama.org/content/basic_usage/" rel="nofollow">Basic Usage</a> page, with reference information on using both single- and multi-agent environments.</p>
<p>Documentation has also been standardized to include descriptions of each environment, with links to documentation and related libraries, and images of the environment for reference (<a href="https://github.com/Farama-Foundation/Shimmy/pull/43" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/43/hovercard">#43</a>, <a href="https://github.com/Farama-Foundation/Shimmy/pull/47" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/47/hovercard">#47</a> <a href="https://github.com/Farama-Foundation/Shimmy/pull/49" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/49/hovercard">#49</a>).</p>
<p>Full example usage scripts are now provided for each environment, allowing users to easily load and interact with an environment without prior knowledge.</p>
<p>Example: run a <code>dm-control</code> environment:</p>
<div class="highlight highlight-source-python notranslate position-relative overflow-auto" data-snippet-clipboard-copy-content="observation, info = env.reset(seed=42)
for \_ in range(1000):
   action = env.action_space.sample()  # this is where you would insert your policy
   observation, reward, terminated, truncated, info = env.step(action)

   if terminated or truncated:
      observation, info = env.reset()
env.close()"><pre><span class="pl-s1">observation</span>, <span class="pl-s1">info</span> <span class="pl-c1">=</span> <span class="pl-s1">env</span>.<span class="pl-c1">reset</span>(<span class="pl-s1">seed</span><span class="pl-c1">=</span><span class="pl-c1">42</span>)
<span class="pl-k">for</span> <span class="pl-s1">_</span> <span class="pl-c1">in</span> <span class="pl-en">range</span>(<span class="pl-c1">1000</span>):
   <span class="pl-s1">action</span> <span class="pl-c1">=</span> <span class="pl-s1">env</span>.<span class="pl-c1">action_space</span>.<span class="pl-c1">sample</span>()  <span class="pl-c"># this is where you would insert your policy</span>
   <span class="pl-s1">observation</span>, <span class="pl-s1">reward</span>, <span class="pl-s1">terminated</span>, <span class="pl-s1">truncated</span>, <span class="pl-s1">info</span> <span class="pl-c1">=</span> <span class="pl-s1">env</span>.<span class="pl-c1">step</span>(<span class="pl-s1">action</span>)

   <span class="pl-k">if</span> <span class="pl-s1">terminated</span> <span class="pl-c1">or</span> <span class="pl-s1">truncated</span>:
      <span class="pl-s1">observation</span>, <span class="pl-s1">info</span> <span class="pl-c1">=</span> <span class="pl-s1">env</span>.<span class="pl-c1">reset</span>()
<span class="pl-s1">env</span>.<span class="pl-c1">close</span>()</pre></div>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Shimmy/compare/v0.2.1...v1.0.0"><tt>v0.2.1...v1.0.0</tt></a></p>

## v0.2.1

*Released on 2023-02-17 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v0.2.1) - [PyPI](https://pypi.org/project/shimmy/v0.2.1/)*

<h1>Release</h1>
<p>This is a minor release that fixes several bugs in dm-control, compatibility with gym <code>v0.21</code> along with bumping dm-control to <code>1.0.10</code> and ale-py to <code>0.8.1</code>.<br>
Additionally, this changes <code>GymV22Environment</code> to <code>GymV21Environment</code> as the environment always implemented gym's <code>v0.21</code> API rather than <code>v0.22</code>. Furthermore, removes a warning previously introduced in gymnasium <code>v0.27.1</code>.</p>
<h2>Bug Fixes</h2>
<ul>
<li>Fixed dm-control step termination and truncation, previously this was the opposite of the specification by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> and @ottofabianin in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1550027484" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/30" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/30/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/30">#30</a></li>
<li>Check if the default wrappers exist before stripping for compatibility with Gym <code>v0.21</code> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/nuance1979/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/nuance1979">@nuance1979</a> in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1561053807" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/34" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/34/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/34">#34</a></li>
<li>Update the list of dm-control environments for 1.0.10 to include humanoid-cmu talk by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1587599919" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/36" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/36/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/36">#36</a></li>
<li>Remove warning that <code>GymV22Environment</code> and <code>GymV26Environment</code> are overwritten and change <code>V22</code> to <code>V21</code> in the <code>GymV22Environment</code> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1550018597" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/29" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/29/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/29">#29</a></li>
<li>Bump ale-py to <code>v0.8.1</code> which includes a number of bug fixes by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1589201269" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/37" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/37/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/37">#37</a>. For all the changes, read the <a href="https://github.com/mgbellemare/Arcade-Learning-Environment/releases/tag/v0.8.1">release notes</a>.</li>
</ul>
<p>Finally, <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/jjshoots/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/jjshoots">@jjshoots</a> and @SiddarGu updated the documentation in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1535920525" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/28" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/28/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/28">#28</a> and <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1517915836" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/25" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/25/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/25">#25</a> respectively.</p>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Shimmy/compare/v0.2.0...v0.2.1"><tt>v0.2.0...v0.2.1</tt></a></p>

## v0.2.0

*Released on 2022-12-14 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v0.2.0) - [PyPI](https://pypi.org/project/shimmy/v0.2.0/)*

<h1>Release notes</h1>
<p>We update Shimmy for Gymnasium v0.27 and this release is not compatible with v0.26 with dm-control due to the Gymnasium Mujoco rendering changing.</p>
<p>New environments supported: dm-lab and dm-control multiagent (soccer)</p>
<h2>Changes</h2>
<ul>
<li>Add some friendly docs on how to get started by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/vwxyzjn/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/vwxyzjn">@vwxyzjn</a> in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1490575123" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/20" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/20/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/20">#20</a></li>
<li>Update gym compatibility environment names by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1446572372" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/16" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/16/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/16">#16</a></li>
<li>Add dm-lab (no tests yet) and dm-control-multiagent by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/jjshoots/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/jjshoots">@jjshoots</a> in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1435298587" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/7" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/7/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/7">#7</a></li>
<li>Add <code>_\_getattr_\_</code> to Gym compatibility env to fix atari preprocessing issue, add registration of dm-lab compatibility environment. by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1495154682" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/22" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/22/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/22">#22</a></li>
</ul>
<h2>New Contributors</h2>
<ul>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/vwxyzjn/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/vwxyzjn">@vwxyzjn</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1490575123" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/20" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Shimmy/pull/20/hovercard" href="https://github.com/Farama-Foundation/Shimmy/pull/20">#20</a></li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Shimmy/compare/v0.1.0...v0.2.0"><tt>v0.1.0...v0.2.0</tt></a></p>

## v0.1.0 (Initial release)

*Released on 2022-11-12 - [GitHub](https://github.com/Farama-Foundation/Shimmy/releases/tag/v0.1.0) - [PyPI](https://pypi.org/project/shimmy/v0.1.0/)*

<p>Shimmy aims to provide compatibility for reinforcement learning environments to be compatible with Gymnasium or PettingZoo.</p>
<p>In this initial release, we provide compatibility for</p>
<ul>
<li>OpenAI Gym: We provide compatibility environments for V22 and V26 environments, <code>GymV22Environment-v0</code> and <code>GymV26Environment-v0</code></li>
<li>dm-control: suite, manipulation and locomotion (currently the soccer environments are not supported)</li>
<li>atari: As ale-py had not added gymnasium support yet, shimmy adds the <code>AtariEnv</code> with a couple of very minor changes that are backward compatible with the gym environments.</li>
<li>openspiel: We support a large number of the environments, however not all of them</li>
</ul>
<p>We aim to have a website soon with install instructions for the different environments in the next few weeks</p>
<p>We are interested in supporting more environment APIs, please add a comment on <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1417362566" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Shimmy/issues/2" data-hovercard-type="issue" data-hovercard-url="/Farama-Foundation/Shimmy/issues/2/hovercard" href="https://github.com/Farama-Foundation/Shimmy/issues/2">#2</a></p>
