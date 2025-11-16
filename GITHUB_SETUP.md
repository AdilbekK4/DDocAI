# Инструкция по публикации на GitHub

## ✅ Локальный репозиторий готов!

У вас есть:
- ✅ 2 коммита с чистым кодом
- ✅ Все основные файлы добавлены
- ✅ README на английском
- ✅ .gitignore настроен

## 📤 Шаги для публикации на GitHub:

### 1. Создайте репозиторий на GitHub

1. Зайдите на https://github.com
2. Нажмите кнопку **"+"** в правом верхнем углу → **"New repository"**
3. Заполните:
   - **Repository name**: `DDocAI` (или любое другое имя)
   - **Description**: `Document Intelligence Service - QR codes, tables, signatures, and stamps detection`
   - **Visibility**: Public (или Private, если нужно)
   - **НЕ** создавайте README, .gitignore или license (они уже есть)
4. Нажмите **"Create repository"**

### 2. Подключите локальный репозиторий к GitHub

После создания репозитория GitHub покажет инструкции. Выполните в PowerShell:

```powershell
# Добавьте remote (замените YOUR_USERNAME на ваш GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/DDocAI.git

# Или если используете SSH:
# git remote add origin git@github.com:YOUR_USERNAME/DDocAI.git

# Проверьте что remote добавлен:
git remote -v
```

### 3. Загрузите код на GitHub

```powershell
# Переименуйте ветку в main (если нужно)
git branch -M main

# Загрузите код
git push -u origin main
```

Если GitHub создал репозиторий с веткой `master`, используйте:
```powershell
git push -u origin master
```

### 4. Проверьте результат

Откройте в браузере: `https://github.com/YOUR_USERNAME/DDocAI`

Вы должны увидеть:
- ✅ Все файлы проекта
- ✅ README.md
- ✅ 2 коммита в истории

## 🔗 Ссылка на репозиторий

После загрузки ссылка будет:
```
https://github.com/YOUR_USERNAME/DDocAI
```

Замените `YOUR_USERNAME` на ваш GitHub username.

## 📝 Альтернатива: GitHub CLI

Если установлен GitHub CLI, можно создать репозиторий из командной строки:

```powershell
# Создать репозиторий и загрузить код одной командой
gh repo create DDocAI --public --source=. --remote=origin --push
```

## ⚠️ Если возникнут проблемы:

### Ошибка: "remote origin already exists"
```powershell
git remote remove origin
git remote add origin https://github.com/YOUR_USERNAME/DDocAI.git
```

### Ошибка: "failed to push some refs"
```powershell
# Если на GitHub есть файлы (README, license), сначала получите их:
git pull origin main --allow-unrelated-histories
# Затем загрузите:
git push -u origin main
```

### Нужна аутентификация
GitHub больше не принимает пароли. Используйте:
- **Personal Access Token** (Settings → Developer settings → Personal access tokens)
- Или **SSH ключи**

