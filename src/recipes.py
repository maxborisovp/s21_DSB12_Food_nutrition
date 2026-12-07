import random
import numpy as np
import pandas as pd
import joblib


class IngredientsForecast:
    """Класс для прогнозирования рейтинга рецепта на основе ингредиентов."""

    def __init__(self, input_ingr, model_path="best_final_model_with_features.pkl"):
        self.my_ingredients = input_ingr.values()

        try:
            model_info = joblib.load(model_path)
            self.model = model_info['model']
            self.model_features = model_info['features']
        except Exception as exc:
            raise ValueError(
                f"Невозможно загрузить модель {model_path}") from exc

    def get_df_to_pred(self):
        """Создает DataFrame для предсказания с правильными признаками."""
        df_to_pred = pd.DataFrame(
            [[0] * len(self.model_features)],
            columns=self.model_features
        )

        for ingr in self.my_ingredients:
            if ingr in self.model_features:
                df_to_pred[ingr] = 1
            else:
                print(f"Ингредиент'{ingr}' не в списке признаков модели")

        return df_to_pred

    def ingredients_predict_rating(self):
        """Предсказывает класс рейтинга для списка ингредиентов."""
        df_to_pred = self.get_df_to_pred()

        missing_features = set(self.model_features) - set(df_to_pred.columns)
        if missing_features:
            raise ValueError(
                f"Missing features in prediction DataFrame: {missing_features}")

        try:
            rating_pred = self.model.predict(df_to_pred)
        except Exception as e:
            raise ValueError(f"Model prediction failed: {e}")

        return rating_pred[0]


class NutritionFacts:

    def __init__(self, input_ingr=None, csv_path="../datasets/nutrition_facts.csv"):
        """
        Инициализация с опциональным словарем ингредиентов.

        Parameters:
        -----------
        input_ingr : dict or None
            Словарь ингредиентов (опционально)
        csv_path : str
            Путь к CSV файлу с питательными данными
        """
        self.input_ingr = input_ingr
        try:
            self.df_nutr_facts = pd.read_csv(csv_path, index_col=0)
        except:
            raise ValueError(f"Doent exist csv {csv_path}")

    def get_nutrition_data(self):
        """Возвращает DataFrame с питательными данными."""
        return self.df_nutr_facts

    def get_ingr_nutr_facts(self, ingr_name):
        return self.df_nutr_facts.loc[ingr_name]

    def print_facts(self):
        if self.input_ingr is None:
            print("No ingredients provided for nutrition facts.")
            return

        for ingr in self.input_ingr:
            print(f"\n{ingr.capitalize()}")
            if self.input_ingr[ingr] not in self.df_nutr_facts.index:
                print(
                    f"We dont have nutrition facts about this ingrident in our database"
                )
                continue
            for fact_name in self.df_nutr_facts.columns:
                fact_value = self.df_nutr_facts.loc[
                    self.input_ingr[ingr], fact_name
                ]
                if fact_value != 0:
                    print(
                        f"{fact_name.capitalize()} - {int(fact_value)}% of Daily Value"
                    )


class SimilarRecipes:

    def __init__(self, input_ingr=None, csv_path="..datasets/similar_recipes.csv"):
        """
        Инициализация с опциональным словарем ингредиентов.

        Parameters:
        -----------
        input_ingr : dict or None
            Словарь ингредиентов (опционально)
        csv_path : str
            Путь к CSV файлу с рецептами
        """
        self.input_ingr = input_ingr
        try:
            self.df_sim_rec = pd.read_csv(csv_path, index_col=0)
        except:
            raise ValueError(f"Doent exist csv {csv_path}")

        if self.input_ingr is not None:
            self.my_ingredients = self.input_ingr.values()

    def get_recipes_data(self):
        """Возвращает DataFrame с рецептами."""
        return self.df_sim_rec

    def top_3_most_recipes(self, min_match_ratio=0.5):
        if self.input_ingr is None:
            print("No ingredients provided for recipe search.")
            return pd.DataFrame()

        try:
            match_count = self.df_sim_rec[self.my_ingredients].sum(axis=1)

            min_matches = int(len(self.my_ingredients) * min_match_ratio)
            res_df = self.df_sim_rec[match_count >= min_matches].copy()

            res_df["match_count"] = match_count[res_df.index]

            res_df = res_df.sort_values(by="match_count", ascending=False)

            res_df = res_df.drop(columns=["match_count"])

        except Exception as exc:
            raise ValueError("Invalid structure of csv file") from exc

        return res_df[:3]

    def print_recipes(self):
        if self.input_ingr is None:
            print("No ingredients provided for recipe search.")
            return

        min_match_ratio = 0.5
        df_res = self.top_3_most_recipes(min_match_ratio)
        if len(df_res) <= 2:
            print(
                f"We found {len(df_res)} similar recipes which include at least {int(len(self.my_ingredients) * min_match_ratio)} of this ingredients"
            )
        for _, row in df_res.iterrows():
            print(
                f"- {row['title']}, rating: {row['rating']}, URL: {row['url']}")


class DailyMenuGenerator:
    """
    Класс для генерации дневного меню из рецептов.

    Использует данные, загруженные другими классами.
    """

    def __init__(self, recipes_data, nutrition_facts_data):
        """
        Инициализация генератора меню.

        Parameters:
        -----------
        recipes_data : pd.DataFrame
            Данные рецептов (из similar_recipes.csv)
        nutrition_facts_data : pd.DataFrame
            Данные о питательных веществах (из nutrition_facts.csv)
        """
        self.recipes = recipes_data
        self.nutrition_facts = nutrition_facts_data

        self.main_nutrients = ['Protein', 'Fat',
                               'Total carbohydrates', 'Sodium', 'Dietary Fiber']

        print(f"Loaded {len(self.recipes)} recipes")
        print(
            f"Loaded {len(self.nutrition_facts)} ingredients with nutrition data")

    def _get_recipe_ingredients(self, recipe):
        """Получает список ингредиентов для рецепта."""
        service_cols = ['title', 'url', 'rating',
                        'breakfast', 'lunch', 'dinner']
        ingredients = []

        for col in self.recipes.columns:
            if col not in service_cols and recipe[col] == 1:
                ingredients.append(col)

        return ingredients

    def _calculate_recipe_nutrients(self, recipe):
        """Вычисляет питательные вещества для рецепта."""
        ingredients = self._get_recipe_ingredients(recipe)
        nutrients = {nutrient: 0.0 for nutrient in self.main_nutrients}

        for ingr in ingredients:
            if ingr in self.nutrition_facts.index:
                for nutrient in self.main_nutrients:
                    if nutrient in self.nutrition_facts.columns:
                        value = self.nutrition_facts.loc[ingr, nutrient]
                        if not pd.isna(value):
                            nutrients[nutrient] += float(value)

        return nutrients

    def _format_nutrients(self, nutrients):
        """Форматирует питательные вещества для вывода."""
        formatted = []
        for nutrient, value in nutrients.items():
            formatted.append(f"- {nutrient.lower()}: {value:.1f}%")
        return "\n".join(formatted)

    def generate_menu(self, n_attempts=100):
        """
        Генерирует дневное меню случайным поиском.

        Parameters:
        -----------
        n_attempts : int
            Количество попыток для поиска меню

        Returns:
        --------
        dict or None
            Лучшее найденное меню или None
        """
        breakfast_recipes = self.recipes[self.recipes['breakfast'] == 1]
        lunch_recipes = self.recipes[self.recipes['lunch'] == 1]
        dinner_recipes = self.recipes[self.recipes['dinner'] == 1]

        if len(breakfast_recipes) == 0 or len(lunch_recipes) == 0 or len(dinner_recipes) == 0:
            print("Not enough recipes for all meals")
            return None

        best_menu = None
        best_total_rating = 0

        for _ in range(n_attempts):
            breakfast = breakfast_recipes.sample(n=1).iloc[0]
            lunch = lunch_recipes.sample(n=1).iloc[0]
            dinner = dinner_recipes.sample(n=1).iloc[0]

            if (breakfast['title'] == lunch['title'] or
                breakfast['title'] == dinner['title'] or
                    lunch['title'] == dinner['title']):
                continue

            breakfast_nutrients = self._calculate_recipe_nutrients(breakfast)
            lunch_nutrients = self._calculate_recipe_nutrients(lunch)
            dinner_nutrients = self._calculate_recipe_nutrients(dinner)

            total_nutrients = {}
            for nutrient in self.main_nutrients:
                total_nutrients[nutrient] = (
                    breakfast_nutrients[nutrient] +
                    lunch_nutrients[nutrient] +
                    dinner_nutrients[nutrient]
                )

            if all(value <= 100 for value in total_nutrients.values()):
                total_rating = breakfast['rating'] + \
                    lunch['rating'] + dinner['rating']

                if total_rating > best_total_rating:
                    best_total_rating = total_rating
                    best_menu = {
                        'breakfast': breakfast,
                        'lunch': lunch,
                        'dinner': dinner,
                        'breakfast_nutrients': breakfast_nutrients,
                        'lunch_nutrients': lunch_nutrients,
                        'dinner_nutrients': dinner_nutrients,
                        'total_nutrients': total_nutrients,
                        'total_rating': total_rating
                    }

        if best_menu:
            print(
                f"Found menu with total rating: {best_menu['total_rating']:.2f}")
        else:
            print("Could not find a suitable menu")

        return best_menu

    def print_menu(self, menu):
        """
        Выводит меню в заданном формате.

        Parameters:
        -----------
        menu : dict
            Меню для вывода
        """
        if not menu:
            print("No menu to display")
            return

        meals = [
            ("BREAKFAST", menu['breakfast'], menu['breakfast_nutrients']),
            ("LUNCH", menu['lunch'], menu['lunch_nutrients']),
            ("DINNER", menu['dinner'], menu['dinner_nutrients'])
        ]

        output = []

        for meal_name, recipe, nutrients in meals:
            output.append(meal_name)
            output.append("-" * 20)
            output.append(f"{recipe['title']} (rating: {recipe['rating']})")
            output.append("Ingredients:")

            ingredients = self._get_recipe_ingredients(recipe)
            for ingr in ingredients[:10]:
                output.append(f"- {ingr}")

            if len(ingredients) > 10:
                output.append(
                    f"... and {len(ingredients) - 10} more ingredients")

            output.append("Nutrients:")
            output.append(self._format_nutrients(nutrients))
            output.append(f"URL: {recipe['url']}")
            output.append("")

        print("\n".join(output))

    def generate_and_print_menu(self, n_attempts=100):
        """Генерирует и выводит меню."""
        menu = self.generate_menu(n_attempts)

        if menu:
            self.print_menu(menu)
            return menu
        else:
            print("Could not generate menu")
            return None


class CheckInput:
    def __init__(self, input_list):
        self.input_list = input_list
        try:
            with open("../datasets/ingredients.txt", "r", encoding="utf-8") as f:
                ingredients = [line.strip() for line in f.readlines()]
            self.list_of_ingr = ingredients
        except Exception as exc:
            raise ValueError(
                'Invalid or doent exist file "../datasets/ingredients.txt"'
            ) from exc

    def check_input_ingr(self):
        ingr_dict = {key: None for key in self.input_list}
        for input_ingr in self.input_list:
            if input_ingr in self.list_of_ingr:
                ingr_dict[input_ingr] = input_ingr
                continue
            for ingr in self.list_of_ingr:
                if "/" in ingr or " or " in ingr:
                    if input_ingr in ingr.split("/") or input_ingr in ingr.split(
                        " or "
                    ):
                        ingr_dict[input_ingr] = ingr
                        break
        none_ingr = [key for key, value in ingr_dict.items() if value is None]
        if len(none_ingr) > 0:
            print(f"We dont have this {none_ingr} ingredients in our data")
        result_ingr_dict = {
            key: value for key, value in ingr_dict.items() if value is not None
        }
        if len(result_ingr_dict) == 0:
            raise ValueError(
                "Invalid ingredients, we dont have any of this on our data"
            )
        return result_ingr_dict
